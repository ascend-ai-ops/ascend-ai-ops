"""Single-node, shared Ray pool. Pin logical roles, keep online traffic live."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, get_native_id
import time

import ray
from alarm_reserve import Permit, alarms
from assistant_drill import Desk
from cpu_sequence import prompts, score
from lease_ledger import Ledger, SCOPE
from lease_worker import initial, train
from reclaim_live import Trainer, wait_for
from pool_review import audit, ready, PERIOD, PHASES, RESOURCES

clock = time.monotonic_ns


@ray.remote(num_cpus=1,max_restarts=0,max_task_retries=0)
class Peer:
    def pid(self):
        return str(os.getpid())

    def stop(self):
        ray.actor.exit_actor()


# Only the operator order opts in. All guarded calls stay on the serial default group.
SPLIT = os.environ.get("OPS_STREAM") == "1" and os.environ.get("OPS_TOKEN_LANE") == "split"
GROUPS = {"concurrency_groups": {"tokens": 1}} if SPLIT else {}


@ray.remote(num_cpus=1,resources={"online":1},max_restarts=0,max_task_retries=0, **GROUPS)
class Service:
    def __init__(self, guarded=False, journal=None):
        self.identity = str(os.getpid())
        self.model = initial().model
        self.examples = prompts(True)
        self.permit = Permit("a")
        self.dispatch = None
        self.meter = None
        if journal is not None:
            from alarm_journal import Dispatch
            if not guarded:
                raise ValueError("missing monitor")
            if os.environ.get("METER_LAYOUT"):
                from meter_overlap import Meter
                self.meter = Meter(os.environ["METER_LAYOUT"],*journal)
            self.dispatch = Dispatch(*journal)
        self.guarded = guarded
        self.count = 0
        self.model_lock = Lock()
        self.completion_lock = Lock()
        self.token_calls = []
        self.guarded_calls = []
        self.route = None
        self.effective_ns = None
        self.pending = None
        self.model.generate(self.examples,greedy=True)

    def pid(self):
        return self.identity

    def decode(self, seq):
        self.count += 1
        begin = clock()
        offset = seq%8*4
        rows = self.examples[offset:offset+4]
        correct = int(score(rows,self.model.generate(rows,greedy=True)).sum())
        return self.identity,begin,clock(),correct

    def install_route(self, decision):
        from inference_receipt import digest
        from site_probe import dispatch_boundary, dispatch_inputs
        if (not SPLIT or not self.dispatch or decision["scope"] != self.dispatch.scope
                or decision["actor"] != self.identity or decision["revision"] != os.environ["GITHUB_SHA"]
                or decision["action"] != "retain_existing_service" or decision["additional_slots"] != 0
                or decision["deployment"] != "hold" or self.route is not None):
            raise PermissionError("unbound service decision")
        # Re-read the mount and limits at the receiving actor before acknowledging this route.
        inputs = dispatch_inputs(self.dispatch.scope[-1], decision["revision"])
        boundary = dispatch_boundary(*inputs, decision["site"]["ray_cpu_slots"], decision["free"],
                                     decision["protected_cpu_slots"], decision["returning"])
        if boundary != decision["site"] or boundary["allowed_actions"] != [decision["action"]]:
            raise PermissionError("different site or disallowed action")
        with self.completion_lock:
            self.route = dict(actor=self.identity, decision_sha256=digest(decision),
                              installed_ns=clock(), completed=self.count)
            return self.route

    def next_token(self, seq, part, ticket=None):
        import torch
        from cpu_sequence import fingerprint
        start = clock()
        if seq != self.count or part not in (0,1):
            raise ValueError("request sequence mismatch")
        if ticket is None:
            if self.effective_ns is not None:
                raise PermissionError("missing active dispatch")
        else:
            from inference_receipt import digest
            key, effective, batch, due, selected = ticket
            if (not self.route or key != self.route["decision_sha256"] or batch != seq
                    or self.effective_ns not in (None, effective)
                    or not self.route["installed_ns"] < effective < due <= selected <= start):
                raise PermissionError("invalid routed request")
            self.effective_ns = effective
        if part == 0:
            self.batch_ticket = ticket
        elif self.batch_ticket != ticket:
            raise ValueError("route changed within request")
        if not hasattr(self, "model_id"):
            self.model_id = fingerprint(self.model)
        rows = self.examples[seq%8*4:seq%8*4+4]
        if part == 0:
            if getattr(self, "prefix", None) is not None:
                raise ValueError("unfinished request")
            prefix = rows
        else:
            prefix = self.prefix
        with self.model_lock, torch.no_grad():
            token = self.model(prefix)[:, -1].argmax(-1, keepdim=True)
            output = torch.cat((prefix, token), dim=1)
            self.prefix = None if part else output
            matches = int(score(rows, output[:, -2:]).sum()) if part else None
        with self.completion_lock:
            if part:
                self.count += 1
            ready = clock()
        result = self.identity, self.model_id, start, ready, token.flatten().tolist(), matches
        if ticket is not None:
            result += (digest([ticket, part, *result]),)
        if SPLIT:
            self.token_calls.append([seq, part, get_native_id(), start, ready, *result[6:]])
        return result

    if SPLIT:
        next_token = ray.method(concurrency_group="tokens")(next_token)

    def lane_trace(self):
        # The caller has drained both queues before collecting these records.
        trace = dict(owner=self.identity, tokens=self.token_calls, protected=self.guarded_calls)
        if self.route is not None:
            trace["route"] = self.route
        return trace

    def probe(self, phase, nonce):
        with self.completion_lock:
            self.pending = (phase, nonce, clock())
            return self.identity,self.pending[2],self.count

    def reserve(self, phase, nonce):
        if not self.guarded or not self.pending or self.pending[:2] != (phase, nonce):
            raise PermissionError("unbound challenge")
        if self.dispatch:
            result = self.dispatch.ask(self.pending,"reserve")
            if result["outcome"]!="reserved":
                if os.environ.get("METER_WAIT"):
                    from alarm_journal import read
                    ledger = read(self.dispatch.path)
                    ledger.update(rev=os.environ["GITHUB_SHA"],mode=os.environ["METER_WAIT"],
                                  failed=result)
                    Path("/tmp/refusal.json").write_text(json.dumps(ledger,sort_keys=True))
                age = result["at"]-self.pending[2]
                raise PermissionError(f"reserve {phase} {result['outcome']} observation_age_ns={age}")
            return result["at"]
        grant = clock()
        if not self.permit.grant(phase,grant/1e9):
            raise PermissionError("not granted")
        return grant

    def withdraw(self):
        if self.dispatch:
            if self.dispatch.ask(self.pending,"withdraw")["outcome"]!="revoked":
                raise RuntimeError("cannot withdraw")
        else:
            self.permit.revoke()

    def meter_report(self):
        return self.meter.collect()

    def close_dispatch(self):
        if self.dispatch.stop()!=0:
            raise RuntimeError("dispatch process failed")
        return self.dispatch.exits

    def consume(self, phase, nonce):
        if not self.guarded or not self.pending or self.pending[:2] != (phase, nonce):
            raise PermissionError("no observation")
        seen = self.pending[2]
        self.pending = None
        if self.dispatch:
            key = phase,nonce,seen
            result = self.dispatch.ask(key,"claim")
            if result["outcome"]!="claimed":
                return result["at"],result["outcome"],None
            outcome = self._execute(phase,key)
            if SPLIT:
                self.guarded_calls.append([phase, get_native_id(), result["at"], clock()])
            return result["at"],"executed",outcome
        checked = clock()
        if checked-seen >= 250_000_000:
            self.permit.revoke()
            return checked,"expired",None
        if not self.permit.consume(phase,9,alarms(),checked/1e9):
            return checked,"revoked",None
        return checked,"executed",self._execute(phase)

    def protected(self, phase):
        if self.guarded:
            raise PermissionError("direct grant disabled")
        grant = clock()
        if not self.permit.grant(phase,grant/1e9) or not self.permit.consume(phase,9,alarms(),clock()/1e9):
            raise RuntimeError("permit refused")
        end,ids,retry = self._execute(phase)
        return self.identity,grant,end,ids,retry

    def _execute(self, phase, key=None):
        trace = self.meter is not None and phase=="other_free"
        if trace:
            from meter_overlap import model_sample
            before = model_sample()
        rows = self.examples[:2]
        with self.model_lock:
            if int(score(rows,self.model.generate(rows,greedy=True)).sum()) != 2:
                raise ValueError("wrong alarm output")
        if self.dispatch:
            after = model_sample() if trace else None
            result_at = clock()
            if trace:
                self.meter.overlap(key[1],before,after)
            receipt = self.dispatch.complete(key,result_at,[r[0] for r in alarms()])
            if trace:
                self.meter.replied()
            return receipt["end"],receipt["ids"],False
        return (clock(),[r[0] for r in alarms()],
                self.permit.consume(phase,9,alarms(),clock()/1e9))


def get(task):
    return ray.get(task,timeout=60)


def traffic(service, d, started, finish, journal=None, route=None):
    if route:
        from inference_receipt import ordered_meter
        with ordered_meter(*journal) as meter:
            send_batches(service, d, started, finish, meter, route)
        d["inference"] = meter.result
        return
    meter = None
    if journal:
        from inference_receipt import Meter
        meter = Meter(*journal)
    send_batches(service, d, started, finish, meter, route)
    if meter:
        d["inference"] = meter.close()


def send_batches(service, d, started, finish, meter, route):
    if meter:
        from inference_receipt import receive
    start = clock()
    i = 0
    while True:
        due = start + i*PERIOD
        waiting = clock()
        if finish.wait(max(0,(due-waiting)/1e9)) and due >= d["stop_ns"]:
            break
        wait = (waiting, clock()) if route else None
        target, ticket = route.select(i, due) if route else (service, None)
        sent = clock()
        if meter:
            who,begin,end,done,correct = receive(target,i,get,meter,ticket,wait)
        else:
            who,begin,end,correct = get(service.decode.remote(i))
            done = clock()
        d["api"].append([i,who,due,sent,begin,end,done,correct])
        started.set()
        i += 1
        if i >= 3000:
            raise TimeoutError("traffic limit")
    d["window"] = [start,d["stop_ns"]]


def alive(pid):
    return Path("/proc",pid).exists()


def snapshot(d, owner, free, active, peer):
    deadline = clock()+30_000_000_000
    while True:
        resources = ray.available_resources()
        row = dict(owner=owner,alive=alive(owner),peer_alive=alive(d["owners"][1]),
                   service_alive=alive(d["owners"][0]),at=clock(),
                   free=[resources.get(key,0) for key in RESOURCES])
        if row["free"] == free and row["alive"] == active and row["peer_alive"] == peer:
            if not row["service_alive"] or ready(row,owner) != (not active):
                raise ValueError("reservation mismatch")
            d["states"].append(row)
            return
        if clock()>deadline:
            raise TimeoutError(row)
        time.sleep(.05)


def alarm(d, service, phase):
    due = clock()
    pid,grant,end,accepted,retry = get(service.protected.remote(phase))
    d["alarms"].append([phase,pid,due,grant,end,clock(),accepted,retry])
    time.sleep(.2)  # observation interval for the independent API stream


def exercise(root, desk, monitor=None, order=None):
    dispatch = monitor.dispatch if monitor else alarm
    joint = order is not None and hasattr(monitor,"bind")
    duty,reviewer = ("ops-duty","ops-reviewer")
    desk.configure(SCOPE,"v1", reviewers=(duty,reviewer))
    ledger = Ledger(desk)
    journal = None
    if order:
        from alarm_journal import create, read
        volume = Path("/meter") if os.environ.get("METER_RECOVERY") else root
        path = str(volume/"alarms.db")
        scope = [*SCOPE,order.run]
        create(path,scope)
        journal = path,scope
    service, peer = Service.remote(monitor is not None,journal), Peer.remote()
    factory = Trainer.options(resources={"training":1})
    worker_args = (str(root), order.run) if order and SPLIT else (str(root),)
    a = factory.remote(*worker_args)
    owners = get([service.pid.remote(),peer.pid.remote(),a.identity.remote()])
    old = owners[-1]
    d = dict(commit=os.environ["GITHUB_SHA"],auto_promote=False,owners=owners,
             capacity=[ray.cluster_resources()[k] for k in RESOURCES],api=[],states=[],alarms=[])
    if joint:
        monitor.bind(root,desk,order,d)
    started, finish = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        stream = None
        if order and os.environ.get("OPS_STREAM") == "1":
            from inference_store import BOOK, MOUNT
            stream = ((MOUNT if SPLIT else root)/BOOK, [*SCOPE, order.run])
        route = None
        if stream and SPLIT:
            from inference_receipt import OnlineRoute
            route = OnlineRoute(owners[0], service)
        live = pool.submit(traffic,service,d,started,finish,stream,route)
        try:
            if not started.wait(10):
                raise TimeoutError("API failed to start")
            snapshot(d,old,[0,0,0],True,True)
            token = ledger.issue(old,120_000_000_000)
            if order:
                order.open(desk)
            for step in (1,2):
                if get(a.prepare.remote(token)) != step or get(a.publish.remote()) != "committed":
                    raise ValueError("initial training")
            dispatch(d,service,PHASES[0])
            task = a.interrupt.remote(token,"inflight" if joint else "stop")
            wait_for(root/"ready")
            peer.stop.remote()
            snapshot(d,old,[1,0,0],True,False)
            try:
                ledger.issue("early",1000)
            except RuntimeError:
                d["early"] = "held"
            if joint:
                monitor.prime(token,old)
            dispatch(d,service,PHASES[1])
            if joint:
                attempt = get(task)
                monitor.settle(desk,attempt)
                d["revoke"] = attempt["status"]
            else:
                desk.incident(SCOPE,"alert",duty)
            if order:
                order.freeze(desk)
            if not joint:
                (root/"continue").touch()
                d["revoke"] = get(task)
            a.stop.remote()
            snapshot(d,old,[2,1,0],False,False)
            ledger.close(token,old)
            dispatch(d,service,PHASES[2])
            if monitor:
                monitor.recover(d)
            if order:
                order.healthy(desk,ledger)
            desk.incident(SCOPE,"alert",reviewer,True)
            if joint:
                monitor.release(desk)
            if order:
                order.manual(desk,ledger)
            b = factory.remote(*worker_args)
            new = get(b.identity.remote())
            owners.append(new)
            snapshot(d,new,[1,0,0],True,False)
            fresh = ledger.issue(new,120_000_000_000)
            if order:
                order.resumed(desk)
            d["stale"] = get(b.prepare.remote(token))
            for step in (3,4):
                if getattr(order,"inspect_states",False):
                    trial = get(b.canary.remote(fresh,step))
                    d.setdefault("canary",[]).append(trial)
                    prepared = trial["step"]
                else:
                    prepared = get(b.prepare.remote(fresh))
                if prepared != step or get(b.publish.remote()) != "committed":
                    raise ValueError("resume")
                if "canary" in d:
                    d["canary"][-1]["committed_at"] = clock()
            dispatch(d,service,PHASES[3])
            d["restored"] = get(b.evaluate.remote(fresh))
            b.stop.remote()
            snapshot(d,new,[2,1,0],False,False)
            ledger.close(fresh,new)
            if order:
                order.drained(desk,monitor)
            if route:
                # The acknowledgement and dispatches share the original 200 ms observation window.
                until = clock() + 200_000_000
                route.install(order.retain_service(desk, ledger, d), get)
                time.sleep(max(0, (until-clock())/1e9))
            else:
                time.sleep(.2)
        finally:
            d["stop_ns"] = clock()
            finish.set()
        live.result()
        if route:
            d["routing"] = route.trace
            d["training_feedback"] = ledger.feedback_receipts()
    d["steps"] = ledger.receipts()
    d["leases"] = ledger.db.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall()
    if order:
        if os.environ.get("METER_LAYOUT"):
            d["meter_overlap"] = get(service.meter_report.remote())
        if SPLIT:
            d["lanes"] = get(service.lane_trace.remote())
        exits = get(service.close_dispatch.remote())
        d["dispatch"] = dict(read(path),exits=exits)
        order.finish(desk,d)
    reference = initial()
    for _ in range(4):
        train(reference)
    d["reference"] = reference.evaluate()
    return d


if __name__ == "__main__":
    ray.init(num_cpus=3,resources={"training":1,"online":1},
             include_dashboard=False,object_store_memory=128*1024**2)
    try:
        with TemporaryDirectory() as directory, closing(Desk(directory)) as desk:
            raw = json.dumps(exercise(Path(directory),desk))
            print(audit(json.loads(raw),os.environ["GITHUB_SHA"]))
            Path("pool.json").write_text(raw)
    finally:
        ray.shutdown()

"""Run model requests across revocation, then carry only the remaining work to a new job."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from handoff_pair import pair,reconcile
from threading import get_native_id
from delivery_pressure import Pressure,pressure_schedule
from delivery_turn import Turn
import pressure_overlap
import irregular
import proof_pipeline
import proof_holdout
from pressure_retest import SUPPORTED,blocks
from delivery_lanes import LANES,STALL_MS,lane_schedule
import json
import os
from pathlib import Path
import secrets
from time import sleep

import ray
import torch

from cpu_sequence import fingerprint
from engine_live import ServiceCore,digest
from engine_path import expected
from handoff_contract import ARRIVALS,ASK,DELAYS,MS,authorize,cases,route
from handoff_store import Ledger
from delivery_protocol import ALLOWED,END,MODES,schedule
from slot_live import Worker,clock,get
from slot_protocol import sha


@ray.remote(num_cpus=1,max_restarts=0,max_task_retries=0)
class Endpoint(ServiceCore):
    def export_joint(self):
        return {k:v.tolist() for k,v in self.models["joint"].state_dict().items()}

    def reserve(self,gen):
        if gen!=self.generation:
            raise ValueError("wrong generation")
        self.epochs.append("joint-torch")
        self.allow = set(ALLOWED)
        return digest(self.predict("joint-torch",self.rows))

    def guarded(self,gen,epoch,i,limit,hold):
        checked = clock()
        if limit is not None and checked>=limit:
            return [checked,None,clock()]
        if epoch==3:
            if gen!=self.generation or i not in self.allow:
                raise ValueError("ungranted fallback")
            self.allow.remove(i)
        result = self.serve(gen,epoch,(i,))[0]
        if hold:
            sleep(max(0,(hold-clock())/1e9))
        return [checked,result,clock()]

    def install(self,weights,identity,scope,allowed):
        model = self.models["joint"]
        model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in weights.items()},strict=True)
        if fingerprint(model)!=identity:
            raise ValueError("different checkpoint")
        check = digest(self.predict("joint-torch",self.rows))
        if check!=expected(0):
            raise ValueError("target preflight failed")
        self.scope,self.allowed = scope,frozenset(allowed)
        return dict(weights=identity,probe=check,key="joint-torch",ready=clock())

    def recover(self,scope,key):
        if scope!=self.scope or key not in self.allowed:
            return None
        i = int(key.split("/")[-1])
        begin = clock()
        result = digest(self.predict("joint-torch",self.rows.roll(i%32,0)))
        return [key,begin,clock(),result]


def boot(fixed):
    return sha([fixed["run"],Path("/proc/sys/kernel/random/boot_id").read_text().strip()])


def issue(scope,approval,probe):
    a,b = DELAYS[approval]
    asked = clock()
    sleep(a/1000)
    issued = clock()
    sleep(b/1000)
    return dict(scope=scope,asked=asked,issued=issued,sent=clock(),probe=probe)


def write_lane(store,args,delay):
    started = clock()
    if delay:
        sleep(STALL_MS/1000)
    receipt = store.deliver(*args)
    receipt.update(writer_id=get_native_id(),started=started)
    return receipt


def run_case(fixed,scope,case,gen,endpoint,trainer,pool,ledger,writer=None,urgent=None,second=None):
    ready = get(endpoint.begin_window.remote(gen,"decoder-replace"))
    probe = get(endpoint.probe.remote(gen,0))
    mode = case.get("mode")
    local = mode=="standby" or mode in LANES+SUPPORTED
    standby = get(endpoint.reserve.remote(gen)) if local else None
    if local and standby!=expected(0):
        raise ValueError("standby probe")
    writes = []
    pipeline = "pipeline" in fixed
    pressure = proof_pipeline.Pipeline(mode,writer,urgent,ledger,second) if pipeline else None
    begin = clock()+15*MS
    if not pipeline and mode in SUPPORTED:
        pressure = Pressure(mode,writer,urgent,ledger,second,begin)
    if case.get("turn"):
        if mode!="shared":
            raise ValueError("ungranted secondary")
        pressure = Turn(pressure,begin)
    arrivals = case.get("arrivals",ARRIVALS)
    sampled = "irregular" in fixed
    if sampled:
        from cpu_runtime import point
        samples = [point()]
        pressure = irregular.Admission(pressure,begin,mode)
    pending,events = {},[]
    job = train = approval = None
    applied = False
    next_index = 0
    while pending or next_index<len(arrivals) or not applied:
        if sampled and clock()-samples[-1][-1]>=fixed["sample_ns"]:
            samples.append(point())
        if sampled or case.get("turn"):
            pressure.tick()
        now = clock()
        if train is None and now>=begin+case["train"]:
            train_sent = clock()
            train = trainer.resume.remote()
        if job is None and now>=begin+ASK:
            job = pool.submit(issue,scope,case["approval"],probe[2])
        if not applied and job is not None and job.done():
            approval = job.result()
            used = clock()
            decision = authorize(scope,approval,used,begin)
            applied = True
        if next_index<len(arrivals) and now>=begin+arrivals[next_index]:
            i = next_index
            next_index += 1
            dispatched = clock()
            epoch,limit = route(case,begin,dispatched,applied and decision=="active")
            if epoch is None and local and i in ALLOWED and dispatched<begin+END:
                epoch,limit = 3,begin+END
            event = dict(index=i,dispatch=dispatched,epoch=epoch,limit=limit)
            events.append(event)
            if epoch is None:
                event["state"] = "frozen"
            else:
                hold = begin+fixed["holds"][str(i)] if (i,epoch) in ((18,0),(39,1)) else None
                if sampled:
                    event["priority"] = i in case["priority"]
                    if i==15:
                        event.update(notice=case["hint"],due=begin+arrivals[i])
                if sampled or pipeline:
                    event["rpc"] = clock()
                ref = endpoint.guarded.remote(gen,epoch,i,limit,hold)
                if sampled or pipeline:
                    event["submitted"] = clock()
                pending[ref] = event
        if pending:
            for ref in ray.wait(list(pending),num_returns=1,timeout=0)[0]:
                event = pending.pop(ref)
                checked,answer,returned = get(ref)
                if sampled or pipeline:
                    event["collected"] = clock()
                event.update(checked=checked,answer=answer,returned=returned)
                if answer is None:
                    event.update(state="stopped",consumed=clock())
                else:
                    i = event["index"]
                    args = (f"{gen}/{i}",i,answer[-1],event["limit"])
                    if mode is None:
                        status,stamp = ledger.accept(ledger.scope,*args)
                        event.update(state=status,consumed=stamp)
                    elif pipeline:
                        site = "flush" if i in (case["at"],case["at"]+1) else "quiet"
                        lag = case["proof_ms"] if i==case["proof_at"] else 0
                        pressure.submit(event,args,site,case["ms"],lag)
                    elif pressure:
                        if case.get("second_ms") and i==case["at"]+1:
                            pressure.submit(event,args,case["site"],case["second_ms"])
                        else:
                            pressure.submit(event,args,case["site"] if i==case["at"] else "quiet",case["ms"])
                    elif mode in LANES:
                        priority = i%16==0 and mode.startswith("split")
                        runner,store = (urgent,second) if priority else (writer,ledger)
                        event.update(enqueued=clock(),lane="priority" if priority else "normal")
                        delayed = mode.endswith("_delay") and i==15
                        writes.append((event,runner.submit(write_lane,store,args,delayed)))
                    elif mode in ("writer","standby"):
                        writes.append((event,writer.submit(ledger.deliver,*args)))
                    else:
                        event.update(ledger.deliver(*args))
        if next_index==len(arrivals) or clock()<begin+arrivals[next_index]:
            sleep(.00045)
    training = get(train)
    if pressure:
        pressure.drain()
    for event,future in writes:
        event.update(future.result(timeout=8))
    if sampled:
        samples.append(point())
    receipt = dict(input=sha(case),ready=ready,probe=probe,begin=begin,finish=clock(),approval=approval,
                decision=decision,applied=used,train_sent=train_sent,training=training,events=events)
    if mode:
        receipt.update(storage=[ledger.journal,ledger.sync],reserve=standby)
    if sampled:
        receipt["samples"] = samples
    if second is not None:
        receipt["second"] = [second.journal,second.sync]
    return receipt


def produce(fixed):
    seed = secrets.randbits(48)
    endpoint = Endpoint.remote("online")
    trainer = Worker.remote("shared")
    workers = get([endpoint.identity.remote(),trainer.identity.remote()])
    catalog = get(endpoint.catalog.remote())
    weights = get(endpoint.export_joint.remote())
    bound = sha([sha(fixed),seed,"source"])
    if "steering" in fixed:
        from delivery_gate_live import exercise
        keys = [f"{gen}/{i}" for gen in range(1,len(fixed["steering"])+1) for i in range(len(ARRIVALS))]
        with ThreadPoolExecutor(1) as pool,ThreadPoolExecutor(1) as writer,ThreadPoolExecutor(1) as urgent:
            def invoke(n,item,stores):
                return run_case(fixed,sha([bound,n]),item,n,endpoint,trainer,pool,stores[0],writer,urgent,stores[1])
            records,accepted,manifests = exercise(bound,keys,[endpoint,trainer],workers,invoke,fixed.get("restricted",False))
    else:
        records,accepted,manifests = run_static(fixed,seed,bound,endpoint,trainer)
    return dict(**({"manifests":manifests} if manifests else {}),seal=sha(fixed),seed=seed,workers=workers,catalog=catalog,weights=weights,
                sample="a",boot=boot(fixed),records=records,accepted=accepted,closed=clock(),
                runtime=[torch.__version__,ray.__version__],remaining=ray.available_resources()["CPU"],
                quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),release=False)


def run_static(fixed,seed,bound,endpoint,trainer):
    if "holdout" in fixed:
        work = list(proof_holdout.schedule(seed))
    elif "pipeline" in fixed:
        work = list(proof_pipeline.schedule(seed))
    elif "irregular" in fixed:
        work = list(irregular.schedule(seed))
    elif "overlap" in fixed:
        work = list(pressure_overlap.blocks(seed))
    elif "plan" in fixed:
        work = list(blocks(seed,fixed))
    elif "pressure" in fixed:
        work = list(pressure_schedule(seed))
    elif "stall_ms" in fixed:
        work = list(lane_schedule(seed))
    else:
        work = list(schedule(seed) if "modes" in fixed else cases(seed))
    keys = {}
    for gen,c in enumerate(work,1):
        name = c.get("mode")
        for i in range(len(ARRIVALS)):
            priority = (name in SUPPORTED or name in LANES and name.startswith("split")) and i%16==0
            keys.setdefault((name,priority),[]).append(f"{gen}/{i}")
    stores = {}
    manifests = {}
    with ExitStack() as stack:
        if fixed.get("confirmed"):
            for name in fixed["modes"]:
                root = Path("/tmp")/name
                root.mkdir()
                participants = keys[name,False]+keys[name,True]
                shards = stack.enter_context(pair(root,bound,name,participants,create=True))
                stores[name,False],stores[name,True] = shards
        else:
            for (name,lane),allowed in keys.items():
                db = Ledger(f"/tmp/source-{name}-{lane}.db",bound,allowed,
                            "writer" if name in LANES+SUPPORTED else name)
                stack.callback(db.close)
                stores[name,lane] = db
        with ThreadPoolExecutor(1) as pool,ThreadPoolExecutor(1) as writer,ThreadPoolExecutor(1) as urgent:
            records = [run_case(fixed,sha([bound,i]),item,i,endpoint,trainer,pool,
                                stores[item.get("mode"),False],writer,urgent,stores.get((item.get("mode"),True)))
                       for i,item in enumerate(work,1)]
        accepted = sorted(row for db in stores.values() for row in db.seal())
    if fixed.get("confirmed"):
        restored = []
        for name in fixed["modes"]:
            participants = keys[name,False]+keys[name,True]
            with pair(Path("/tmp")/name,bound,name,participants) as shards:
                summary = reconcile(shards,bound,name,participants)
                if summary["unconfirmed"]:
                    raise ValueError("uncertain service")
                manifests[name] = sha(summary)
                restored.extend(summary["accepted"])
        if sorted(restored)!=accepted:
            raise ValueError("reopen mismatch")
    return records,accepted,manifests


def consume(fixed,source,grant):
    if (grant["owner"]!="successor" or grant["source"]!=sha(source) or grant["seal"]!=sha(fixed)
            or grant["boot"]==boot(fixed) or grant["release"] is not False):
        raise ValueError("wrong assignment")
    from handoff_review import source_review
    profile = ("holdout" if "holdout" in fixed else "pipeline" if "pipeline" in fixed else "irregular" if "irregular" in fixed else "turn" if "restricted" in fixed else "overlap" if "overlap" in fixed else "live" if "steering" in fixed else "retest" if "plan" in fixed else "confirmed" if fixed.get("confirmed") else "pressure" if "pressure" in fixed
               else "lanes" if "stall_ms" in fixed else "modes" in fixed)
    validated,_ = source_review(fixed,source,fixed["commit"],fixed["run"],paired=profile)
    if grant!=validated:
        raise ValueError("changed successor grant")
    scope = sha(grant)
    target = Endpoint.remote("online")
    keys = grant["keys"]
    setup = get(target.install.remote(source["weights"],grant["weights"],scope,keys))
    denied = get([target.recover.remote(grant["source"],keys[0]),
                  target.recover.remote(scope,source["accepted"][0][0])])
    if denied!=[None,None]:
        raise ValueError("resurrected source grant")
    path = "/tmp/handoff.db"
    ledger = Ledger(path,scope,keys)
    responses = []
    for base in range(0,len(keys),16):
        refs = [target.recover.remote(scope,key) for key in keys[base:base+16]]
        for key,start,done,body in get(refs):
            state,stamp = ledger.accept(scope,key,int(key.split("/")[-1]),body)
            responses.append([key,start,done,body,state,stamp])
    ledger.close()
    # Lost delivery acknowledgement: reopen the same ledger, retry every receipt.
    ledger = Ledger(path,scope,keys)
    repeats = [list(ledger.accept(scope,k,int(k.split("/")[-1]),digest))
               for k,_,_,digest,_,_ in responses]
    receipts = ledger.seal()
    ledger.close()
    return dict(grant=scope,boot=boot(fixed),setup=setup,denied=denied,results=responses,
                repeats=repeats,accepted=receipts,closed=clock(),release=False,
                quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),runtime=[torch.__version__,ray.__version__])


if __name__=="__main__":
    def read(file):
        return json.loads(Path("/"+file+".json").read_bytes())
    ray.init(num_cpus=3,include_dashboard=False,object_store_memory=128*1024**2)
    try:
        fixed = read("seal")
        result = produce(fixed) if os.environ["SAMPLE"]=="a" else consume(fixed,read("source"),read("grant"))
        Path("/tmp/result.json").write_text(json.dumps(result,separators=(",",":")))
    finally:
        ray.shutdown()

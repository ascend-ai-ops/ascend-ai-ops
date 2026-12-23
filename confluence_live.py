"""One host, concurrent Ray inference and training driven by live lab telemetry."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
import json
import os
from pathlib import Path
from secrets import randbelow
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

import ray
from assistant_drill import Desk
from lease_bill import Line
from lease_ledger import Ledger, SCOPE
from lease_worker import Worker, initial, train
from observability.live import api, wait
from observability.path_live import run
from pool_live import Service, clock, get, traffic
from shared_link import transfer


@ray.remote(num_cpus=1,resources={"training":1},max_restarts=0,max_task_retries=0)
class Job(Worker):
    def warm(self):
        initial()

    def begin(self, directory):
        self.directory = directory
        self.pending = None
        self.refused = []

    def compute(self, token):
        start = clock()
        step = self.prepare(token)
        return start, clock(), step, self.pending[2]

    def finish(self, replica):
        if Path(replica).read_bytes()!=self.pending[2]:
            raise ValueError("bad replica")
        result = self.publish()
        if result == "denied":
            self.refused.append(self.pending)
        elif self.publish() != "duplicate":
            raise ValueError("non-idempotent commit")
        self.pending = None
        return result

    def retry(self):
        results = []
        for candidate in self.refused:
            self.pending = candidate
            results.append(self.publish())
        self.pending = None
        return results


def exercise(root, desk, service, job, mode, arm, rates):
    get(job.begin.remote(str(root)))
    pid, worker = get(service.pid.remote()), get(job.identity.remote())
    ledger = Ledger(desk)
    desk.configure(SCOPE, "v1")
    trial = dict(mode=mode, arm=arm, api=[], service=pid, worker=worker, events=[], meter=[])
    token = route = pending = None
    started, finished = Event(), Event()

    def notify(phase):
        nonce = uuid4().hex
        who,seen,total = get(service.probe.remote(phase,nonce))
        grant = get(service.reserve.remote(phase,nonce))
        checked,decision,response = get(service.consume.remote(phase,nonce))
        done = clock()
        return [phase,who,seen,total,grant,checked,decision,response,done]

    def line(name, step, reversal=""):
        trial["meter"].append(asdict(Line(name,*SCOPE,arm,step,worker,-1 if reversal else 1,reversal)))

    def observe(i, frame):
        nonlocal token, route, pending
        next_route = frame["decision"].get("path")
        event = dict(at=clock(), route=next_route, outcome=None, compute=None)
        if token and next_route!=route:
            ledger.close(token,worker)
            token = None
        if pending:
            file, step, event_id = pending
            event["outcome"] = get(job.finish.remote(str(file)))
            if event["outcome"]=="denied":
                line("reverse-"+event_id,step,event_id)
            pending = None
        route = next_route
        replica = root/f"frame-{i}"
        data = b""
        purpose = "alarm"
        if route and i<10:
            if token is None:
                token = ledger.issue(worker,90_000_000_000)
            start, end, step, data = get(job.compute.remote(token))
            event["compute"] = [start,end,step]
            pending = replica,step,"attempt-"+str(i)
            line(pending[2],step)
            purpose = "checkpoint"
        elif frame["case"]=="controller_rebuild":
            # Copy only the first already committed checkpoint to a new
            # scratch replica. This is maintenance traffic, never training.
            data = (root/"frame-0").read_bytes()
            purpose = "replica"
        event.update(kind=purpose,progress=len(ledger.receipts()),
                     service_ns=rates[i],
                     link=transfer(data,replica,f"{arm}-{i}",mode,notify,rates[i],proportional=True))
        trial["events"].append(event)

    with ThreadPoolExecutor(1) as senders:
        requests = senders.submit(traffic,service,trial,started,finished)
        try:
            if not started.wait(15):
                raise TimeoutError("no inference traffic")
            trial["frames"] = run(observe)
            trial["retries"] = get(job.retry.remote())
            trial["restored"] = get(job.evaluate.remote(token))
            ledger.close(token,worker)
            trial["steps"] = ledger.receipts()
            trial["leases"] = ledger.db.execute(
                "SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall()
        finally:
            trial["stop_ns"] = clock()
            finished.set()
            requests.result()
    return trial


def main():
    ray.init(num_cpus=2,resources={"training":1,"online":1},
             include_dashboard=False,object_store_memory=128*1024**2)
    try:
        wait(lambda: api("health")["database"]=="ok")
        api("datasources",dict(uid="ops-prom",name="Ops",type="prometheus",
                               access="proxy",url="http://127.0.0.1:9090"))
        service = Service.remote(True)
        trainer = Job.remote("")
        control = initial()
        for _ in range(2):
            train(control)
        proof = dict(commit=os.environ["GITHUB_SHA"],release=False,control=control.evaluate(),trials=[])
        get(trainer.warm.remote())
        proof["design"] = "service-budget-v1"
        # Generate the schedules only on the runner. Both arms receive the
        # same byte rates. The policy can see only its current service estimate.
        for pair, modes in enumerate((("bounded","priority"),("priority","bounded"))):
            rates = [(260+randbelow(131) if i in (2,3) else 20+randbelow(41))*1_000_000
                     for i in range(11)]
            for mode in modes:
                arm = f"{pair}-{mode}"
                with TemporaryDirectory() as directory, closing(Desk(directory)) as desk:
                    row = exercise(Path(directory),desk,service,trainer,mode,arm,rates)
                    proof["trials"].append(row)
                    print(arm,"batches",len(row["api"]),"progress",len(row["steps"]))
        Path("/tmp/confluence.json").write_text(json.dumps(proof))
    finally:
        ray.shutdown()


if __name__=="__main__":
    main()

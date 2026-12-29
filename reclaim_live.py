"""Verify actual Ray capacity return before replacement on an isolated host."""
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import ray

from assistant_drill import Desk
from lease_ledger import Ledger, SCOPE
from lease_worker import Worker, initial, train
from reclaim_review import audit, CASES, released


def wait_for(path):
    until = time.monotonic()+60
    while not path.exists():
        if time.monotonic() > until:
            raise TimeoutError(str(path))
        time.sleep(.01)


@ray.remote(num_cpus=1, max_restarts=0, max_task_retries=0)
class Trainer(Worker):
    def canary(self,token,step):
        from order_apply import prepare
        return prepare(self,token,step)

    def interrupt(self, token, case):
        root = Path(self.directory)
        step = self.prepare(token)
        (root/"writing").write_text(str(step))
        (root/"writing").replace(root/"ready")
        wait_for(root/"continue")
        if case == "inflight":
            from hashlib import sha256
            when = time.monotonic_ns()
            (root/"publishing").touch()
            status = self.publish()
            attempt = dict(owner=self.owner,step=step,digest=sha256(self.pending[2]).hexdigest(),
                           start=when,finish=time.monotonic_ns(),status=status)
            if self.pending_feedback is not None:
                attempt["feedback"] = self.pending_feedback
            return attempt
        if case == "stop":
            return self.publish()
        if case == "lost":
            if self.publish() != "committed":
                raise RuntimeError("missing final checkpoint")
            # The commit survives. No application receipt reaches the driver.
            ray.actor.exit_actor()
        os._exit(42)

    def stop(self):
        ray.actor.exit_actor()


def available():
    return ray.available_resources().get("CPU", 0)


def start_worker(directory):
    actor = Trainer.remote(directory)
    owner = ray.get(actor.identity.remote(), timeout=60)
    end = time.monotonic()+15
    while available() != 0:
        if time.monotonic() >= end:
            raise RuntimeError("CPU not reserved")
        time.sleep(.05)
    if not Path("/proc",owner).exists():
        raise RuntimeError("worker not visible")
    return actor, owner, dict(busy=available(),polls=[])


def reclaim(ledger, token, pid, proof, start):
    # Neither actor errors nor a stop request are sufficient to release a lease.
    while True:
        sample = dict(owner=pid, alive=Path("/proc",pid).exists(), cpu=available(),
                      elapsed_ns=time.monotonic_ns()-start)
        proof["polls"].append(sample)
        if released(pid, [sample]):
            ledger.close(token,pid)
            return
        if sample["elapsed_ns"] > 30_000_000_000:
            raise TimeoutError(sample)
        time.sleep(.05)


def exercise(case, root, desk):
    desk.configure(SCOPE,"v1", reviewers=("ops-duty","ops-reviewer"))
    ledger = Ledger(desk)
    a, first, old_exit = start_worker(str(root))
    old = ledger.issue(first, 120_000_000_000)
    for step in (1,2):
        if (ray.get(a.prepare.remote(old)) != step or ray.get(a.publish.remote()) != "committed"):
            raise RuntimeError("warmup failed")
    pending = a.interrupt.remote(old, case)
    wait_for(root/"ready")
    prepared = int((root/"ready").read_text())
    before = len(ledger.receipts())
    if case == "stop":
        desk.incident(SCOPE,case,"ops-duty")
    start = time.monotonic_ns()
    (root/"continue").touch()
    try:
        terminal = ray.get(pending, timeout=30)
    except ray.exceptions.RayActorError:
        terminal = "actor_lost"
    if case == "stop":
        a.stop.remote()
    else:
        desk.incident(SCOPE,case,"ops-duty")
    desk.incident(SCOPE,case,"ops-reviewer",True)
    try:
        ledger.issue("early",1000)
    except RuntimeError:
        blocked = True
    else:
        raise RuntimeError("premature admission")
    reclaim(ledger,old,first,old_exit,start)
    durable = len(ledger.receipts())
    b, second, new_exit = start_worker(str(root))
    fresh = ledger.issue(second,120_000_000_000)
    stale = ray.get(b.prepare.remote(old))
    resumed = []
    for step in range(durable+1,5):
        resumed.append(ray.get(b.prepare.remote(fresh)))
        if ray.get(b.publish.remote()) != "committed":
            raise RuntimeError("resume failed")
    evaluation = ray.get(b.evaluate.remote(fresh))
    start = time.monotonic_ns()
    b.stop.remote()
    reclaim(ledger,fresh,second,new_exit,start)
    return dict(case=case,owners=[first,second],before=before,prepared=prepared,terminal=terminal,
                old_exit=old_exit,new_exit=new_exit,blocked=blocked,stale=stale,durable=durable,
                resumed=resumed,steps=ledger.receipts(),evaluation=evaluation,
                leases=ledger.db.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall())


if __name__ == "__main__":
    ray.init(num_cpus=1, include_dashboard=False, object_store_memory=128*1024**2)
    try:
        reference = initial()
        for _ in range(4):
            train(reference)
        data = dict(commit=os.environ["GITHUB_SHA"], auto_promote=False, runs=[],
                    cluster_cpu=ray.cluster_resources()["CPU"], reference=reference.evaluate())
        for case in CASES:
            with TemporaryDirectory() as directory, closing(Desk(directory)) as desk:
                result = exercise(case,Path(directory),desk)
                print(case,result["terminal"],result["durable"],flush=True)
                data["runs"].append(result)
        raw = json.dumps(data)
        print(audit(json.loads(raw),data["commit"]))
        Path("reclaim.json").write_text(raw)
    finally:
        ray.shutdown()

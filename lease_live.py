"""Preempt a trained update before its commit and swap Ray workers on one host."""
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from assistant_drill import Desk
from lease_ledger import Ledger, SCOPE
from lease_worker import Worker, initial, train
from lease_review import audit


def exercise(directory, a, b, call):
    with closing(Desk(directory)) as desk:
        desk.configure(SCOPE, "v1", reviewers=("ops-duty","ops-reviewer"))
        ledger = Ledger(desk)
        old, new = [call(w, "identity") for w in (a,b)]
        token = ledger.issue(old, 60_000_000_000)
        events = []
        def invoke(worker, method, *args):
            value = call(worker, method, *args)
            events.append([old if worker is a else new, method, value])

        for _ in range(3):
            invoke(a, "prepare", token)
            invoke(a, "publish")
        invoke(a, "publish")
        invoke(a, "prepare", token)
        desk.incident(SCOPE, "freeze", "ops-duty")
        invoke(a, "publish")
        invoke(a, "prepare", token)
        desk.incident(SCOPE, "freeze", "ops-reviewer", True)
        invoke(a, "publish")
        try:
            ledger.issue(new, 60_000_000_000)
        except RuntimeError:
            events.append([new, "capacity", "held"])
        ledger.close(token, old)
        fresh = ledger.issue(new, 60_000_000_000)
        invoke(a, "prepare", fresh)
        for _ in range(3):
            invoke(b, "prepare", fresh)
            invoke(b, "publish")
        invoke(a, "publish")
        end = call(b, "evaluate", fresh)
        ledger.close(fresh, new)
        invoke(b, "publish")
        leases = ledger.db.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall()
        receipts = ledger.receipts()
    reference = initial()
    for _ in range(6):
        train(reference)
    return dict(commit=os.environ.get("GITHUB_SHA","local"), events=events, leases=leases,
                steps=receipts, restored=end, continuous=reference.evaluate(), auto_promote=False)


if __name__ == "__main__":
    import ray
    ray.init(num_cpus=2, include_dashboard=False, object_store_memory=128*1024**2)
    try:
        actor = ray.remote(num_cpus=1, max_restarts=0, max_task_retries=0)(Worker)
        with TemporaryDirectory() as directory:
            a, b = actor.remote(directory), actor.remote(directory)
            def call(worker, method, *args):
                return ray.get(getattr(worker, method).remote(*args), timeout=60)
            result = exercise(directory, a,b,call)
            from resume_probe import study
            replay=study(directory,result)
            Path("resume.json").write_text(json.dumps(replay))
            Path("lease.json").write_text(json.dumps(result))
            print("LEASE", json.dumps(result))
            print(audit(json.loads(Path("lease.json").read_text()), os.environ["GITHUB_SHA"]))
    finally:
        ray.shutdown()

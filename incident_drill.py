"""Cross-domain drill with deterministic ordering of independent SQLite clients."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

from assistant_drill import Desk
from business_review import Policy, Request, review
from tenant_drill import JOB, advance, evidence, reconcile, recover
import tenant_drill

TARGET = (JOB.tenant, JOB.number)
OTHER = (JOB.tenant, "west")


def resume(desk, scope, epoch, payload, known):
    if scope != (JOB.tenant, JOB.number):
        raise PermissionError("wrong order")
    with desk.control:
        desk.control.execute("BEGIN IMMEDIATE")
        _, mode, current = desk.current(scope)
        return recover(JOB, payload, known, mode == "auto" and current == epoch)


def blocked(fn, *args):
    try:
        fn(*args)
    except PermissionError:
        return
    raise AssertionError("expected refusal")


def drill():
    with TemporaryDirectory() as directory, closing(Desk(directory)) as admin:
        for scope in (TARGET, OTHER):
            admin.configure(scope, "v1", reviewers=("ops-duty","ops-reviewer"))
            admin.open_request(scope, "repair", "pump")
        old = admin.current(TARGET)[2]
        pending, proceed = Event(), Event()

        class DelayedDesk(Desk):
            def _deliver(self, *args):
                pending.set()
                if not proceed.wait(30):
                    raise TimeoutError("missing policy transition")
                return super()._deliver(*args)

        def submit():
            with closing(DelayedDesk(directory)) as worker:
                return worker.submit(TARGET, "repair")

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(submit)
            try:
                if not pending.wait(10):
                    raise TimeoutError("missing pending intent")
                proc = subprocess.run([sys.executable, "-B", tenant_drill.__file__, "--interrupt", directory],
                                      timeout=10, capture_output=True, text=True)
                if proc.returncode != 42:
                    raise RuntimeError("missing worker failure")
                known, trace = map(json.loads, proc.stdout.splitlines())
                raw = (Path(directory)/"checkpoint").read_bytes()
                admin.incident(TARGET, "alert", "ops-duty")
                admin.change(TARGET, "v2", mode="manual")
                _, _, mode, epoch, frozen = admin.snapshot(TARGET)
                policy = Policy(epoch, "investigating" if frozen else "clear", mode == "manual",
                                frozenset({"duty"}), 1, 0)
                decision = review(Request(*TARGET, "candidate", "pinned", "planner"),
                                  [], {TARGET:policy}, 99)
                blocked(resume, admin, TARGET, old, raw, known)
                blocked(admin.incident, TARGET, "alert", "ops-duty", True)
                neighbour = admin.submit(OTHER, "repair")
                admin.incident(TARGET, "alert", "ops-reviewer", True)
                blocked(resume, admin, TARGET, admin.current(TARGET)[2], raw, known)
                admin.change(TARGET, "v1", mode="auto")
                blocked(resume, admin, TARGET, old, raw, known)
            finally:
                proceed.set()
            status = future.result(timeout=10)
        # Restart before issuing fresh work. An old request may not reappear.
        with closing(Desk(directory)) as restored:
            stale = restored.submit(TARGET, "repair")
            weight = resume(restored, TARGET, restored.current(TARGET)[2], raw, known)
            restored.open_request(TARGET, "fresh", "pump")
            fresh = restored.submit(TARGET, "fresh")
            tickets = restored.tool.execute("SELECT project,request FROM tickets ORDER BY project").fetchall()
        ledger = evidence(JOB)
        bill = ledger.pop("billing")
        before = reconcile(JOB, ledger)
        ledger["billing"] = bill
        after = reconcile(JOB, ledger)
        if (decision != "security_hold" or status != stale or stale != "hold"
                or neighbour != "confirmed" or fresh != "confirmed"
                or tickets != [(TARGET[1], "fresh"), (OTHER[1], "repair")]
                or weight != advance(0., 0, 12) or (before, after) != ("pending", "matched")):
            raise AssertionError("incident invariant failed")
        return dict(security=decision, stale=stale, tickets=tickets,
                    checkpoint=known["checkpoint"], restored=known["step"],
                    replayed=trace["last_executed"]-known["step"], finished=12,
                    synthetic_bill=[before, after], auto_promote=False)


if __name__ == "__main__":
    print(json.dumps(drill()))

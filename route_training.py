"""CPU policy update spanning two adjacent observations in a synthetic site."""
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from assistant_drill import Desk
from lease_ledger import Ledger, SCOPE
from lease_worker import Worker, initial, train
from path_replay import recorded, DIGEST
from route_review import audit


def drill(directory):
    events = []
    with closing(Desk(directory)) as desk:
        desk.configure(SCOPE, "v1")
        ledger = Ledger(desk)
        token = None
        pending = None
        path = None
        denied = []
        timeline = list(recorded())
        for i, (case, route) in enumerate(timeline):
            outcome = None
            prepared = None
            if token and route != path:
                ledger.close(token, path)
                denied.append(pending)
                token = None
            if pending:
                outcome = pending.publish()
                pending = None
            if route:
                if not token:
                    token = ledger.issue(route, 60_000_000_000)
                if i+1 < len(timeline):
                    pending = Worker(directory)
                    pending.owner = route
                    prepared = pending.prepare(token)
            path = route
            events.append([case,route,outcome,prepared,len(ledger.receipts())])
        retries = [worker.publish() for worker in denied]
        final = Worker(directory)
        final.owner = path
        result = final.evaluate(token)
        ledger.close(token, path)
        leases = ledger.db.execute("SELECT owner,closed FROM leases ORDER BY rowid").fetchall()
        rows = ledger.receipts()
    control = initial()
    for _ in range(2):
        train(control)
    return dict(commit=os.environ.get("GITHUB_SHA","local"), archive=DIGEST,
                events=events, retries=retries, leases=leases, progress=rows,
                restored=result, continuous=control.evaluate(), release=False)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        data = drill(directory)
        Path("routed.json").write_text(json.dumps(data))
        print(audit(json.loads(Path("routed.json").read_text()),data["commit"]))

"""Exercise the actual pre-update gate with a broken in-memory restore."""
from contextlib import closing
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch
from assistant_drill import Desk
from lease_ledger import Ledger,SCOPE
from lease_worker import Worker,restore


def exercise():
    with TemporaryDirectory() as directory, closing(Desk(directory)) as desk:
        desk.configure(SCOPE,"v1")
        ledger=Ledger(desk)
        worker=Worker(directory)
        token=ledger.issue(worker.owner,60_000_000_000)
        worker.prepare(token)
        if worker.publish()!="committed":
            raise ValueError("missing baseline")
        before=ledger.receipts()
        # A failed new attempt must also drop a previously staged, unpublished update.
        worker.prepare(token)
        def broken(policy,state,step):
            restore(policy,state,step)
            for item in policy.optimizer.state.values():
                item["exp_avg"].zero_()
        with patch("lease_worker.restore",broken), patch("lease_worker.train") as train:
            try:
                worker.prepare(token)
            except ValueError as exc:
                if str(exc)!="restore mismatch: adam":
                    raise
            else:
                raise ValueError("accepted incorrect moments")
            train.assert_not_called()
        if worker.publish()!="denied" or ledger.receipts()!=before:
            raise ValueError("unexpected publication")
        if worker.prepare(token)!=2 or worker.publish()!="committed":
            raise ValueError("recovery failed")
        ledger.close(token,worker.owner)
        return dict(rejected="adam",extra_steps=0,final_steps=len(ledger.receipts()),release=False)


if __name__=="__main__":
    print("FAULT",json.dumps(exercise()))

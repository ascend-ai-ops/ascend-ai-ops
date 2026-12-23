"""Shadow-only feature search. Never called by the lease authority."""
from contextlib import closing
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from assistant_drill import Desk
from checkpoint_lab import evaluate, investigate
from lease_ledger import Ledger, SCOPE
from shard_review import audit

REVISION = "1b3af1ea9da98eaba9b16cf19d682c3733b9fa05"
ARCHIVE = "cf04f1c35bb637a3efeb36f95d8c0338deba1135dc6cedd991988a161a774dfc"
BASE = ("payload_match", "unfrozen")
INITIAL = BASE + ("same_epoch",)
EXTRA = ("same_owner", "open", "before_deadline")


def evidence():
    raw = Path(__file__).with_name("examples").joinpath("shards-51274202139.json").read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("modified training record")
    data = json.loads(raw)
    audit(data, REVISION)
    return data


def observation(fields, allowed):
    # The shared search compares measured outcomes with the success target.
    return dict(observations=fields, expected=True, resumed=allowed)


def development(data):
    return [observation(dict(payload_match=payload == data["steps"][step-1][3],
                             unfrozen=not frozen, same_epoch=lease == current),
                        outcome == "committed")
            for step,payload,lease,current,frozen,outcome,_ in data["attempts"][:3]]


def challenge(faults, slack):
    """The clock and principal are synthetic. SQLite makes the actual commit decision."""
    with TemporaryDirectory() as directory, closing(Desk(directory)) as desk:
        desk.configure(SCOPE, "v1", reviewers=("ops-duty","ops-reviewer"))
        now = 1000
        ledger = Ledger(desk, clock=lambda: now)
        token = ledger.issue("restore", 100)
        if "same_epoch" in faults:
            desk.incident(SCOPE, "hold", "ops-duty")
            desk.incident(SCOPE, "hold", "ops-reviewer", True)
        if "open" in faults:
            ledger.close(token, "restore")
            ledger.issue("restore", 100)
        owner = "other" if "same_owner" in faults else "restore"
        now = 1100+slack if "before_deadline" in faults else 1099-slack
        bound, epoch, deadline, closed = ledger.db.execute(
            "SELECT owner, epoch, until_ns, closed FROM leases WHERE token=?", (token,)).fetchone()
        _, _, _, current, frozen = desk.snapshot(SCOPE)
        payload = b"synthetic checkpoint"
        fields = dict(payload_match=True, unfrozen=not frozen, same_epoch=epoch == current,
                      same_owner=bound == owner, open=closed is None, before_deadline=now < deadline)
        try:
            allowed = ledger.commit(token, owner, 1, payload) == "committed"
        except PermissionError:
            allowed = False
        if bool(ledger.receipts()) != allowed or allowed != (not faults):
            raise ValueError("authority and fixture disagree")
        return observation(fields, allowed)


def propose(rows, fields, available):
    result = investigate(rows, fields, available)
    for task in result["challenge"]:
        task["anchor"] = "new_step_committed"
    return result


def study():
    traces = development(evidence())
    first = propose(traces, BASE, INITIAL)
    if first["candidate"] is None:
        raise ValueError("no candidate on development")
    # Perturb remaining contract dimensions individually, holding the candidate fixed.
    dimensions = [key for key in INITIAL+EXTRA if key not in first["candidate"]]
    probes = [challenge((),0)] + [challenge((key,),0) for key in dimensions]
    gap = propose(probes, first["candidate"], INITIAL)
    extended = propose(probes, first["candidate"], INITIAL+EXTRA)
    if extended["candidate"] is None:
        raise ValueError("additional observations required")
    # Freeze both candidate lists before generating compound tests.
    factors = ("same_epoch",) + EXTRA
    held = [challenge(pair, 7) for pair in combinations(factors, 2)]
    held += [challenge((), slack) for slack in (1, 50, 99)]
    return dict(first=first, gap=gap, extended=extended,
                development=evaluate(traces, BASE), singles=evaluate(probes, first["candidate"]),
                held_size=len(held), before=evaluate(held, first["candidate"]),
                after=evaluate(held, extended["candidate"]), release=False)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))

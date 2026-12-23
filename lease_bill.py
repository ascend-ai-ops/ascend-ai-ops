"""Synthetic invoice contract: one unit per durable policy update, not per attempt."""
from collections import Counter
from dataclasses import dataclass
from lease_review import audit
from tenant_drill import JOB


@dataclass(frozen=True)
class Line:
    event: str
    tenant: str
    order: str
    run: str
    step: int
    owner: str
    units: int
    reverses: str = ""


def settle(data, revision, run, lines):
    audit(data, revision)
    return _match(data["steps"], run, lines)


def settle_reclaim(data, revision, run, case, lines):
    from reclaim_review import audit as review_exit
    review_exit(data, revision)
    rows = [row for row in data["runs"] if row["case"] == case]
    if len(rows) != 1:
        return "invalid"
    return _match(rows[0]["steps"], f"{run}/{case}", lines)


def _match(steps, run, lines):
    expected = Counter((step, owner) for step,owner,_,_ in steps)
    seen, reversed_ids = {}, set()
    billed = Counter()
    # Rebuild from the complete append-only history. Delivery order is irrelevant.
    for line in lines:
        if ((line.tenant, line.order, line.run) != (JOB.tenant, JOB.number, run)
                or not line.event or type(line.units) is not int or type(line.step) is not int
                or line.step < 1 or line.units not in (-1,1)
                or bool(line.reverses) != (line.units == -1)):
            return "invalid"
        if seen.setdefault(line.event, line) != line:
            return "conflict"
    for line in seen.values():
        key = line.step, line.owner
        if line.reverses:
            original = seen.get(line.reverses)
            if original is None:
                return "pending"
            if (original.units != 1 or (original.step,original.owner) != key
                    or line.reverses in reversed_ids):
                return "conflict"
            reversed_ids.add(line.reverses)
        billed[key] += line.units
    # A fully reversed attempt has no outstanding units. Keep negative entries
    # visible and compare the exact key set independently of Counter semantics.
    outstanding = {key: units for key, units in billed.items() if units != 0}
    return "matched" if outstanding == dict(expected) else "pending"


def match_epochs(steps, leases, run, meter):
    """Validate the owner generation even for attempts later reversed."""
    released = {(owner,epoch) for owner,epoch,state in leases if state=="released"}
    if not released or len(released) != len(leases):
        return "pending"
    lines = []
    for row in meter:
        line = Line(**row["line"])
        if type(row["epoch"]) is not int or (line.owner,row["epoch"]) not in released:
            return "invalid"
        lines.append(line)
    if any((owner,epoch) not in released for _,owner,epoch,_ in steps):
        return "invalid"
    return _match(steps,run,lines)

"""Single-use alarm reserve for the synthetic evening drill only."""

from evening import audit, trace


def alarms():
    return [row for row in trace(7) if row[1:3] == ("alarm", 9)]


class Permit:
    """Owned by the serial worker. The controller must preauthorise each round."""
    def __init__(self, role):
        self.role = role
        self.used = set()
        self.active = None

    def grant(self, case, now):
        if self.role != "a" or case in self.used or self.active is not None:
            return False
        self.used.add(case)
        self.active = (case, now + 5.0)
        return True

    def revoke(self):
        self.active = None

    def consume(self, case, tick, group, now):
        if (self.active is None or self.active[0] != case or not now < self.active[1]
                or tick != 9 or group != alarms()):
            return False
        # An uncertain RPC must be reconciled, never retried using the same grant.
        self.revoke()
        return True


def observe(rows, actors, challenge, expected, elapsed):
    if not 0 <= elapsed < 3 or len(rows) != 2 or len(set(actors.values())) != 2:
        return False
    for role, row in zip(("a", "b"), rows):
        if (row.get("actor") != actors[role] or row.get("challenge") != challenge
                or row.get("role") != role or type(row.get("calls")) is not int
                or row["calls"] != expected[role]):
            return False
    return True


CASES = ("authorized", "revoked", "stale")


def verify(cases, baseline):
    if set(cases) != set(CASES):
        raise ValueError("missing outage scenario")
    for case in CASES:
        item = cases[case]
        report = item["report"]
        allowed = case == "authorized"
        if (item["fresh"] is not (case != "stale") or item["granted"] is not True
                or item["revoked"] is not (case == "revoked")
                or item["accepted"] is not allowed or item["replayed"] is not False
                or item["recovery_epochs"] != 2):
            raise ValueError("inconsistent outage controls")
        if not allowed:
            if report != baseline:
                raise ValueError("unconfirmed capacity must not change baseline")
            continue
        if report != audit(trace(7), report["receipts"], [], "closing"):
            raise ValueError("altered alarm receipts")
        if [r for r in report["receipts"] if r[0] == 9] != [[9, 0, [j[0] for j in alarms()]]]:
            raise ValueError("reserve scope")
        if report["unfinished"] or any(v["on_time"] != v["offered"]
                                       for v in report["scores"].values()):
            raise ValueError("service regression")
    return {"guarded": 2, "negative_controls": 2, "release": False}

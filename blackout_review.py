"""Independently verify scrape outage, one-use reserves and training readmission."""
import json
from pathlib import Path
import sys
from pool_review import audit as pool_audit

AGE = 250_000_000
ORDER = ("busy","expired","revoked","other_free","moving","resumed")


def recovery(rows):
    if len(rows) < 2:
        return False
    for row,epoch in zip(rows[-2:],(2,3)):
        if (row["up"] != [1] or row["epoch"] != [epoch] or row["training"] != [1]
                or row["online"] != [0] or row["failed"] < 1):
            return False
    return rows[-2]["at"] < rows[-1]["at"]


def audit(d, revision):
    summary = pool_audit(d, revision)
    readings = d["readings"]
    if len(readings) != 5:
        raise ValueError("observation count")
    first, down, absent, one, two = readings
    if (first["up"] != [1] or first["epoch"] != [1] or first["training"] != [0]
            or first["online"] != [0] or first["failed"] != 0):
        raise ValueError("missing healthy start")
    for row in (down,absent):
        if (row["up"] != [0] or row["failed"] < 1
                or any(row[k] for k in ("epoch","training","online"))):
            raise ValueError("did not observe missing exporter")
    if (not recovery(readings) or d["admission"] != [False,False,True]
            or any(a["failed"]>b["failed"] for a,b in zip(readings,readings[1:]))):
        raise ValueError("unsafe recovery")
    states = [r["at"] for r in d["states"]]
    if not (states[0] < first["at"] < states[1] < down["at"] < states[2] <
            absent["at"] < one["at"] < two["at"] < d["admitted_ns"] < states[3]):
        raise ValueError("wrong monitoring order")
    probes = d["probes"]
    if [r["phase"] for r in probes] != list(ORDER) or len({r["nonce"] for r in probes}) != 6:
        raise ValueError("missing or reused challenge")
    accepted = {r[0]:r for r in d["alarms"]}
    prior = 0
    for row in probes:
        phase = row["phase"]
        issued,seen,checked = row["due"],row["seen"],row["checked"]
        if (not prior < issued <= seen <= checked or row["pid"] != d["owners"][0]
                or row["online"] != 0 or row["count"] < 1 or not row["nonce"]):
            raise ValueError("invalid direct observation")
        prior = checked
        if (checked-seen >= AGE) != (phase=="expired"):
            raise ValueError("unexpected probe age")
        if phase in ("expired","revoked"):
            if (row["decision"] != phase or not down["at"] < issued <= checked < states[2]
                    or row["revoked"] != (phase=="revoked")):
                raise ValueError("unsafe reserve")
        else:
            alarm = accepted[phase]
            if (row["decision"] != "executed" or row["revoked"] or alarm[2] != issued
                    or not seen <= alarm[3] <= checked <= alarm[4]):
                raise ValueError("unmatched alarm")
    if not (first["at"] < accepted["busy"][2] and accepted["moving"][5]<absent["at"]):
        raise ValueError("alarm outside outage")
    return dict(summary, failed_scrapes=two["failed"],denied=2, recovered=True)


if __name__ == "__main__":
    print(audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2]))

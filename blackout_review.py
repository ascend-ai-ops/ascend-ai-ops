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
    first, second = rows[-2:]
    for row in (first,second):
        if (row["up"] != [1] or len(row["epoch"]) != 1 or row["training"] != [1]
                or row["online"] != [0] or row["failed"] < 1):
            return False
    epoch = first["epoch"][0]
    return (epoch >= 2 and epoch == int(epoch) and second["epoch"] == [epoch+1]
            and first["failed"] == second["failed"]
            and 0 < second["at"]-first["at"] <= 2_000_000_000)


def audit(d, revision, *, new_epoch=3, stalled=False):
    summary = pool_audit(d, revision, new_epoch=new_epoch)
    readings = d["readings"]
    flap = d.get("flap") is True
    if len(readings) != (7 if flap else 5):
        raise ValueError("observation count")
    first, down, absent, one = readings[:4]
    two = readings[-1]
    if flap:
        loss, again = readings[4:6]
        if (loss["epoch"] or loss["training"] or loss["online"] or loss["up"] != [0]
                or loss["failed"] <= one["failed"] or not one["at"] < loss["at"] < again["at"] < two["at"]):
            raise ValueError("missing second outage")
    healthy = [one,again,two] if flap else [one,two]
    for epoch, row in enumerate(healthy,2):
        if (row["epoch"] != [epoch] or row["up"] != [1] or row["training"] != [1]
                or row["online"] != [0]):
            raise ValueError("wrong recovery sample")
    if (first["up"] != [1] or first["epoch"] != [1] or first["training"] != [0]
            or first["online"] != [0] or first["failed"] != 0):
        raise ValueError("missing healthy start")
    if stalled and down != dict(up=[],epoch=[],online=[],training=[],failed=0,at=down["at"]):
        raise ValueError("proxy silence is not a scrape failure")
    for row in ((absent,) if stalled else (down,absent)):
        if (row["up"] != [0] or row["failed"] < 1
                or any(row[k] for k in ("epoch","training","online"))):
            raise ValueError("did not observe missing exporter")
    decisions = [recovery(readings[:i]) for i in range(3,len(readings)+1)]
    if (decisions != [False]*(len(decisions)-1)+[True] or d["admission"] != decisions
            or any(a["failed"]>b["failed"] for a,b in zip(readings,readings[1:]))):
        raise ValueError("unsafe recovery")
    states = [r["at"] for r in d["states"]]
    if not (states[0] < first["at"] < states[1] < down["at"] < states[2] <
            absent["at"] < one["at"] < two["at"] < d["admitted_ns"] < states[3]):
        raise ValueError("wrong monitoring order")
    probes = d["probes"]
    expected = ["busy","other_free","expired","revoked","moving","resumed"] if stalled else list(ORDER)
    if [r["phase"] for r in probes] != expected or len({r["nonce"] for r in probes}) != 6:
        raise ValueError("missing or reused challenge")
    accepted = {r[0]:r for r in d["alarms"]}
    prior = 0
    for row in probes:
        phase = row["phase"]
        issued,seen,checked = row["due"],row["seen"],row["checked"]
        if (not prior < issued <= seen <= checked or row["pid"] != d["owners"][0]
                or row["online"] != 0 or row["count"] < 1 or not row["nonce"]):
            raise ValueError("invalid direct observation")
        if row["count"] != sum(r[5] <= seen for r in d["api"]):
            raise ValueError("inconsistent service counter")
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
    outage_batches = sum(down["at"] <= row[2] and row[6] <= absent["at"] for row in d["api"])
    if not outage_batches or not down["at"] < accepted["other_free"][2]:
        raise ValueError("no traffic under outage")
    return dict(summary, outage_batches=outage_batches, failed_scrapes=two["failed"],denied=2, recovered=True)


if __name__ == "__main__":
    print(audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2]))

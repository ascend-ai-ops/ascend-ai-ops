"""Reproduce the same decision on a fresh pair of hosts, keeping every failed window."""
import json
from statistics import median

from alarm_review import require,same
from cpu_sharing import MODES
from cpu_sharing_review import compare
from cut_review import fingerprint
from quota_cadence_review import vote
from sharing_evidence import ROOT,load,replay,table

SECOND = "51456137873"
PIN = "38dafab050e398b249441329b15d36a96fe89c21a6545164e150e94056c0f816"


def holdout():
    def read(suffix):
        return json.loads((ROOT/f"sharing-{SECOND}-{suffix}.json").read_bytes())
    d = read("review")
    for g in "AB":
        d["samples"][g]["trials"] = [read(g+i) for i in "12345678"]
    return d


def summarize(report):
    gauges = table(report)
    result = {}
    for mode in MODES:
        series = [w for host in report["pairs"].values() for arm in host.values() for w in arm[mode]]
        out = {field:sum(gauges[g+"/"+mode][field] for g in "AB")
               for field in ("timely","protected","clear","full","steps","throttled")}
        result[mode] = dict(**out,median_wait_ns=median(w["infer"]["wait_ns"] for w in series),
                            median_span_ns=median(w["duration_ns"] for w in series),
                            max_p95_ns=max(w["p95_ns"] for w in series))
    return result


def deviations(report,mode):
    gaps = []
    for host,pairs in report["pairs"].items():
        for arm,d in pairs.items():
            for i,(base,candidate) in enumerate(zip(d["free"],d[mode])):
                reasons = vote(base,candidate)
                if not reasons:
                    continue
                other = d["free"][1-i]
                gaps.append(dict(host=host,arm=arm,pass_number=i+1,veto=reasons,
                    missed=180-candidate["timely"],protected_lost=len(set(base["protected"])-set(candidate["protected"])),
                    p95_ns=candidate["p95_ns"],steps=candidate["steps"],floor=(9*base["steps"]+9)//10,
                    other_floor=(9*other["steps"]+9)//10,throttled=candidate["nr_throttled"]))
    return gaps


def audit(first,second):
    development = replay(first)
    require(second["key"]==SECOND+"-1" and second["rev"]==first["rev"] and fingerprint(second)==PIN,
            "wrong repeat revision or evidence")
    for field in ("host","seed"):
        require(len({s[field] for d in (first,second) for s in d["samples"].values()})==4,"reused host or draw")
    frozen = [m for m,v in development["summary"].items() if v["decision"]=="retest"]
    require(frozen==["both"],"development selection")
    trial = compare(second["samples"],second["rev"],second["key"])
    require(same(trial,second["decision"]),"different repeat verdict")
    advance = trial["summary"][frozen[0]]["decision"]=="retest"
    return dict(first=summarize(development),second=summarize(trial),review=trial["summary"],
                selected=frozen[0],failures=deviations(trial,frozen[0]),
                action="independent-pilot-review" if advance else "keep-reference",release=False)


def denied_table():
    second = holdout()
    result = audit(load(),second)
    require(result["action"]=="keep-reference","repeat was not denied")
    return table(second["decision"])


if __name__=="__main__":
    print(json.dumps(audit(load(),holdout()),sort_keys=True))

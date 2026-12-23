"""Reconstruct the archived holdout and expose per-window service and training failures."""
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from clock_review import END
from cut_review import fingerprint
from sharing_method_review import compare,score
from sharing_proposal import GOAL

ROOT = Path(__file__).with_name("examples")
RUN = "51460317564"
REV = "0a43cdb6a80e2831a05964ab16aa9b47a91388b1"
PIN = "cc3d6084ecbc6b0dbfb2331380ef6aaf481ade54859cf51278fdfa543186d1a9"


def load():
    def read(label):
        return json.loads((ROOT/f"method-run-{RUN}-{label}.json").read_bytes())
    data = read("review")
    for g in "ABC":
        data["samples"][g]["trials"] = [t for n in "123" for t in read(g+n)]
    return data


def replay(data):
    require(data["rev"]==REV and data["key"]==RUN+"-1" and fingerprint(data)==PIN,"unrecognized holdout")
    result = compare(data["samples"],data["proposal"],REV,data["key"])
    require(same(result,data["decision"]),"different holdout verdict")
    return result


def diagnose(data):
    """Post-hoc only. Count on-time updates separately from work ending after the window."""
    hosts = {}
    for g,s in data["samples"].items():
        rates,steps = [],{}
        for trial in s["trials"]:
            receipt = trial["receipt"]
            for w in receipt["runs"]:
                tr = w["training"]
                rates.append(tr["trainer_cpu_ns"]/len(tr["updates"]))
                steps.setdefault(receipt["mode"],[]).append(sum(b<=END for a,b in tr["updates"]))
        require(len(rates)==24 and all(len(v)==8 for v in steps.values()),"incomplete diagnostics")
        hosts[g] = dict(median_cpu_per_update_ns=median(rates),
                        step_ranges={k:[min(v),max(v)] for k,v in steps.items()},
                        all_below_floor=all(max(v)<GOAL["minimum_steps"] for v in steps.values()))
    return hosts


def summary(result):
    totals,failures = {},[]
    roles = {"base":"free",**{m:v["selected"] for m,v in result["results"].items()}}
    for role,name in roles.items():
        series = []
        for g,groups in result["pairs"].items():
            for arm,d in groups.items():
                for i,(base,w) in enumerate(zip(d["free"],d[name])):
                    s = score(base,w)
                    series.append(w)
                    if s["veto"]:
                        failures.append(dict(host=g,role=role,arm=arm,pass_number=i+1,
                            missed=180-w["timely"],lost=len(set(base["protected"])-set(w["protected"])),
                            steps=w["steps"],target=max(GOAL["minimum_steps"],(9*base["steps"]+9)//10),
                            veto=s["veto"]))
        require(len(series)==24,"incomplete review")
        totals[role] = dict(timely=sum(w["timely"] for w in series),steps=sum(w["steps"] for w in series),
            protected=sum(len(w["protected"]) for w in series),full=sum(w["timely"]==180 for w in series),
            span_ns=median(w["duration_ns"] for w in series),wait_ns=median(w["infer"]["wait_ns"] for w in series),
            min_steps=min(w["steps"] for w in series))
    return dict(totals=totals,failed=failures)


if __name__=="__main__":
    data = load()
    result = replay(data)
    print(json.dumps(dict(summary(result),hosts=diagnose(data),**{k:v for k,v in result.items() if k!="pairs"}),sort_keys=True))

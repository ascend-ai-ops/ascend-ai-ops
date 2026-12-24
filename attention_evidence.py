"""Replay the isolated engine comparison. Keep workload fitness and proposal quality separate."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from attention_plan import ENGINES,METHODS,reasons
from attention_review import audit_stage,grade,review
from cut_review import fingerprint
from forecast_review import fits
from learning_draw import LABELS
from proposal_replay import order

ROOT = Path(__file__).with_name("examples")
REV = "9e74990a62078dab3372edd32e3860f95bd8b84f"
RUN = "51468323934"
PIN = "68c8fe73a8f8fca6b044874130b6471c28a3599129a26a236b9945768eab8d25"


def load():
    def read(label):
        return json.loads((ROOT/f"attention-{RUN}-{label}.json").read_bytes())
    return dict(read("review"),early={g:read("before-"+g) for g in LABELS},
                later={g:read("future-"+g) for g in LABELS})


def replay(d):
    require(d["rev"]==REV and d["key"]==RUN+"-1" and fingerprint(d)==PIN,"different engine archive")
    report = review(d["early"],d["later"],REV,d["key"])
    require(same(report,d["decision"]),"engine decision mismatch")
    return report


def aggregate(rows,trials):
    require(len(rows)==16 and len(trials)==4,"incomplete comparison")
    return dict(timely=sum(r["timely"] for r in rows),protected=sum(len(r["protected"]) for r in rows),
                full=sum(r["timely"]==180 for r in rows),fits=sum(map(fits,rows)),
                steps=sum(r["steps"] for r in rows),floor=min(r["steps"] for r in rows),
                cpu_ns=median(r["cpu_ns"] for r in rows),span_ns=median(r["duration_ns"] for r in rows),
                wait_ns=median(r["infer"]["wait_ns"] for r in rows),
                prepare_ns=median(t["receipt"]["compile"]["prepare_ns"] for t in trials),
                export_ns=median(t["receipt"]["compile"]["export_ns"] for t in trials),
                graph_bytes=median(t["receipt"]["compile"]["graph_bytes"] for t in trials),
                peak=max(t["peak"] for t in trials),elapsed_ns=sum(t["stop"]-t["start"] for t in trials))


def stage(d,held):
    decision = order()
    by_engine = {m:[] for m in ENGINES}
    containers = {m:[] for m in ENGINES}
    by_host = {}
    veto = Counter()
    gains = []
    for g in LABELS:
        raw = d["later"][g] if held else d["early"][g]["early"]
        group,_ = audit_stage(raw,g,REV,d["key"],held,decision)
        trials = {t["receipt"]["compile"]["variant"]:t for t in raw["trials"]}
        host = {}
        for mode in ENGINES:
            rows = list(group[mode].values())
            by_engine[mode].extend(rows)
            containers[mode].append(trials[mode])
            host[mode] = dict(timely=sum(r["timely"] for r in rows),steps=sum(r["steps"] for r in rows),
                              target=sum(map(fits,rows)),protected=sum(len(r["protected"]) for r in rows))
        for arm,a in group["last"].items():
            b = group["table"][arm]
            veto.update(reasons(a,b))
            gains.append(100*(a["cpu_ns"]-b["cpu_ns"])/a["cpu_ns"])
        by_host[g] = host
    return dict(engines={m:aggregate(v,containers[m]) for m,v in by_engine.items()},hosts=by_host,
                median_cpu_saving_pct=median(gains),at_least_ten=sum(x>=10 for x in gains),veto=dict(veto))


def cases(report):
    """Expose failures separately from the two selectors' costs."""
    rows = [(g,r) for g,host in report["hosts"].items() for r in host]
    changed,failed = [],[]
    errors = {m:[] for m in METHODS}
    for g,r in rows:
        label = dict(host=g,arm=r["arm"])
        if r["choice"]["plain"]!=r["choice"]["reserve"]:
            changed.append(dict(label,choices=r["choice"],available=r["available"]))
        for method,selected in r["choice"].items():
            alternatives = [name for name,ok in r["available"].items() if ok]
            if selected is not None and not r["available"][selected]:
                errors[method].append(dict(label,selected=selected,alternatives=alternatives,
                                           metrics=r["metrics"][selected]))
        if r["veto"]:
            failed.append(dict(label,reasons=r["veto"],metrics=r["metrics"]))
    return dict(changed=changed,failed=failed,errors=errors)


def summary(d):
    report = replay(d)
    return dict(details=cases(report),calibration=stage(d,False),held=stage(d,True),
                policies={g:{m:grade(rows,m) for m in METHODS} for g,rows in report["hosts"].items()},
                **{k:v for k,v in report.items() if k!="hosts"})


if __name__=="__main__":
    print(json.dumps(summary(load()),sort_keys=True))

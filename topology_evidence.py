"""Rebuild raw CPU trials and distinguish same-window bias from later forecast errors."""
import json
from pathlib import Path
from statistics import median
import sys

from alarm_review import require,same
from cut_review import fingerprint
from proposal_replay import order
from reference_questions import cpu
from topology_draw import proposal
from topology_review import LABELS,LAYOUTS,POOLS,audit,cleared,review

ROOT = Path(__file__).with_name("examples")
REV = "24a4ab969caeab80262d7959f17806daeafa5378"
RUN = "51473036108"
PIN = "850b153ef170d5cef53c0de4269df4badcd7b3655f6de48d8a4858a958c17596"


def load():
    def read(label):
        return json.loads((ROOT/f"topology-{RUN}-{label}.json").read_bytes())
    return dict(read("review"),early={g:read("before-"+g) for g in LABELS},
                later={g:read("future-"+g) for g in LABELS})


def replay(d,ray=None):
    require(d["rev"]==REV and d["key"]==RUN+"-1" and fingerprint(d)==PIN,"changed topology evidence")
    report = review(d["early"],d["later"],REV,d["key"])
    require(same(report,d["decision"]),"review mismatch")
    decision = order()
    if ray:
        sys.path.insert(0,str(Path(ray).resolve()))
        from ray_ascend.cpu_pools import contrast
    for label,ticket in d["early"].items():
        early = ticket["early"]
        rows,_ = audit(early,label,REV,d["key"],False,decision)
        require(same(proposal(rows),ticket["proposal"]),"changed forecasts")
        for stage in (early,d["later"][label]):
            device = stage["topology"]
            if ray:
                mapping = device["siblings"]
                require(same(contrast(list(map(int,mapping)),mapping),stage["masks"]),"planner drift")
            for layout,mask in stage["masks"].items():
                q = cpu(device,mask)
                require(q["shared"]==(["core"] if layout=="striped" else []) and not q["unknown"],
                        "unexpected overlap")
    return report


def impact(groups):
    summary = {}
    for l in LAYOUTS:
        for p in POOLS:
            rows = [r for h in groups for r in h["actual"][l].values()]
            old = [cleared(r,p,"apart") for r in rows]
            ok = [cleared(r,p,"solo") for r in rows]
            summary[l+"/"+p] = dict(
                windows=len(rows),solo=sum(r["solo"] for r in rows),
                resident=sum(r[p]["resident"] for r in rows),
                median_loss=median(r["solo"]-r[p]["resident"] for r in rows),
                lost=sum(not v for v in ok),false_clear=sum(a and not b for a,b in zip(old,ok)),
                false_stop=sum(b and not a for a,b in zip(old,ok)),
                guest=sum(r[p]["viable"] for r in rows),
                both=sum(r[p]["viable"] and v for r,v in zip(rows,ok)),
                late=sum(r[p]["late"] for r in rows),
                protected_late=sum(r[p]["protected_late"] for r in rows))
    return summary


def summarize(report):
    hosts = report["hosts"]
    return dict(fresh=[k for k,v in hosts.items() if v["fresh"]],placements=impact(list(hosts.values())),
                per_host={k:impact([v]) for k,v in hosts.items()},forecasts=report["scores"],
                release=report["release"])


if __name__=="__main__":
    print(json.dumps(summarize(replay(load(),*sys.argv[1:])),sort_keys=True))

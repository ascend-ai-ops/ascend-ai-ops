"""Do not disguise a long idle gap by resetting the original first-completion clock."""
import json
from pathlib import Path
import sys

from engine_path import BUDGET_MS
from engine_idle import PAIRS,idle_seal
from engine_review import audit
from slot_protocol import MS,SLO,sha
from slot_review import need


def summarize(rows):
    out = {}
    for label in PAIRS:
        group = [r for r in rows if r["treatment"]==label]
        need(len(group)==8,"incomplete arm")
        table = out[label] = {}
        for shape in ("paced","burst"):
            subset = [r for r in group if r["shape"]==shape]
            need(len(subset)==4,"shape coverage")
            stats = {k:sum(r[k] for r in subset) for k in
                     ("offered","miss","ordinary","priority","updates","overlap","replica","candidate","during")}
            for key in ("wakeup","restored","resumed","wait","next_request"):
                stats[key] = max(r[key] for r in subset)
            stats["switch_over"] = sum(r["first_ns"][0]>BUDGET_MS*MS for r in subset)
            stats["legacy_over"] = sum(r["first_ns"][1]>BUDGET_MS*MS for r in subset)
            stats["control_over"] = sum(r["restored"]>BUDGET_MS*MS for r in subset)
            stats["before_traffic"] = sum(r["restored"]<r["next_request"] for r in subset)
            stats["resumed_over"] = sum(r["resumed"]>SLO["batch_ms"]*MS for r in subset)
            stats["legacy_max"] = max(r["first_ns"][1] for r in subset)
            table[shape] = stats
    return out


def compare(a,b,fixed,commit,run):
    need(sha(fixed)==sha(idle_seal(commit,run)) and a["seed"]!=b["seed"],"quiet trial")
    sites,decisions = {},{}
    for raw,sample in ((a,"a"),(b,"b")):
        _,rows = audit(raw,fixed,sample,recovery=True)
        sites[sample] = summarize(rows)
    for label in PAIRS:
        if not label.endswith("@timer"):
            continue
        baseline = label.replace("@timer","@arrival")
        reasons = []
        for site,table in sites.items():
            for shape,new in table[label].items():
                prefix = site+"/"+shape+"/"
                old = table[baseline][shape]
                if new["control_over"] or new["before_traffic"]!=4:
                    reasons.append(prefix+"control")
                if new["switch_over"]:
                    reasons.append(prefix+"activation")
                if new["legacy_over"]:
                    reasons.append(prefix+"first completion")
                if new["wait"]>SLO["train_wait_ms"]*MS or new["updates"]!=4*SLO["updates"]:
                    reasons.append(prefix+"training")
                if (new["priority"] or new["resumed_over"] or new["ordinary"]>old["ordinary"]
                        or new["miss"]>old["miss"]):
                    reasons.append(prefix+"service")
                if not new["replica"] or not new["overlap"]:
                    reasons.append(prefix+"missing exposure")
        decisions[label] = dict(status="reject" if reasons else "review",reasons=reasons)
    return dict(windows=128,sites=sites,decisions=decisions,release=False)


if __name__=="__main__":
    def read(tag):
        return json.loads(Path("slot-"+tag+".json").read_bytes())
    print(json.dumps(compare(read("a"),read("b"),read("seal"),*sys.argv[1:]),indent=2))

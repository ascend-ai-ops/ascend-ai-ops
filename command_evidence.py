"""Recheck all retained prediction windows and keep the failed candidates in view."""
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from command_review import ROTATION,rotated
from cut_review import fingerprint
from retry_delivery import audit

ROOT = Path(__file__).with_name("examples")
TRIAL = "51446590122"


def load():
    base = json.loads((ROOT/"commands-51445656813.json").read_bytes())
    names = ["review",*ROTATION.keys()]
    meta,*packs = [json.loads((ROOT/f"commands-{TRIAL}-{name}.json").read_bytes()) for name in names]
    trial = dict(meta,samples=dict(zip(ROTATION,packs)))
    require(fingerprint(base)=="9bebf3d66fe07513f9a40878b048cc6552aab7c2d443f99a63beb7616229aa7d"
            and fingerprint(trial)=="73e681081f5bd3edd5e691c86e1291cafbcbeadbabdd840aeaa91657bb6855e7","unexpected command evidence")
    return base,trial


def summarize(trial):
    result = rotated(trial["samples"],trial["rev"],trial["key"])
    require(same(result,trial["decision"]),"different command review")
    summary = {}
    probe = {False:[],True:[]}
    delivery = result["delivery"]
    for host,modes in result["hosts"].items():
        for mode,arm in modes.items():
            for native,n,elapsed in arm["probe"]:
                probe[native].append(elapsed/n)
            for cell,r in arm["metrics"].items():
                base = modes["direct"]["metrics"][cell]
                served = delivery["deliveries"][host][mode][cell]
                sample = dict(cpu_change=round(100*(r["thread_ns"]/base["thread_ns"]-1),2),
                              hits=r["hits"],steps=r["steps"],served=served["timely"],
                              overcount=served["overcount"],retry=served["retried_on_time"],
                              customer_p95_ns=served["p95_ns"])
                summary.setdefault(cell,{}).setdefault(mode,{})[host] = sample
    return dict(summary=summary,key_ns=[round(median(probe[k]),2) for k in (False,True)],
                next=result["next"],veto=result["veto"],extra=delivery["additional_veto"],
                release=False)


def replay():
    base,trial = load()
    first = audit(base)
    outcome = summarize(trial)
    return dict(first_veto=first["original_veto"],first_extra=first["additional_veto"],**outcome)


if __name__=="__main__":
    data = replay()
    print(json.dumps({k:v for k,v in data.items() if k!="summary"},sort_keys=True))

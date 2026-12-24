"""Pin raw paired clocks. Separate placement mistakes from exhausted capacity."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from attention_plan import ENGINES
from cotenant_plan import METHODS,plan
from cotenant_review import audit,review,score
from cut_review import fingerprint
from learning_draw import LABELS
from proposal_replay import order

ROOT = Path(__file__).with_name("examples")
REV = "5ad0172c4d8864fafeefdabd1db2f7b673ae9283"
RUN = "51471017139"
PIN = "18c35f018ba807bc15ec333cd007fb3674db61bd90029906f5299ba42e951dde"


def load():
    def read(label):
        return json.loads((ROOT/f"cotenant-{RUN}-{label}.json").read_bytes())
    return dict(read("review"),early={g:read("before-"+g) for g in LABELS},
                later={g:read("future-"+g) for g in LABELS})


def replay(d):
    require(d["rev"]==REV and d["key"]==RUN+"-1" and fingerprint(d)==PIN,"changed tenant archive")
    report = review(d["early"],d["later"],REV,d["key"])
    require(same(report,d["decision"]),"changed decision")
    # Independent review above also validates the live selector against every early row.
    decision = order()
    for g,ticket in d["early"].items():
        rows,_ = audit(ticket["early"],g,REV,d["key"],False,decision)
        require(same(plan(rows,g),ticket["proposal"]),"online selection drift")
    return report


def impact(hosts):
    pairs = [r for group in hosts.values() for r in group]
    results = {}
    for engine in ENGINES:
        shared = [r["actual"]["shared/"+engine] for r in pairs]
        apart = [r["actual"]["apart/"+engine] for r in pairs]
        require(all(a["resident"]==b["reference"] for a,b in zip(apart,shared)),"unpaired control")
        results[engine] = dict(shared_steps=sum(a["resident"] for a in shared),
                               apart_steps=sum(a["resident"] for a in apart),
                               median_loss=median(a["reference"]-a["resident"] for a in shared),
                               resident_veto=sum("resident" in a["veto"] for a in shared),
                               only_resident=sum(a["veto"]==["resident"] for a in shared),
                               shared_good=sum(not a["veto"] for a in shared),
                               apart_good=sum(not a["veto"] for a in apart))
    return results


def errors(hosts,method):
    mistakes,causes = [],Counter()
    for g,group in hosts.items():
        for r in group:
            key = r["predicted"][method]
            offers = r["actual"]
            viable = [k for k,v in offers.items() if not v["veto"]]
            if key in viable or (not key and not viable):
                continue
            if not key:
                cause = "unnecessary-wait"
            elif not viable:
                cause = "no-fit"
            elif any(k.split("/")[0]==key.split("/")[0] for k in viable):
                cause = "same-pool"
            else:
                cause = "other-pool"
            causes[cause] += 1
            mistakes.append(dict(host=g,arm=r["arm"],placed=key,alternative=viable,cause=cause,
                                 veto=offers[key]["veto"] if key else []))
    return dict(counts=dict(causes),cases=mistakes)


def summary(data):
    r = replay(data)
    return dict(scores=r["scores"],repeat=r["repeat"],release=False,impact=impact(r["hosts"]),
                feasible=sum(any(not c["veto"] for c in x["actual"].values())
                             for group in r["hosts"].values() for x in group),
                errors={m:errors(r["hosts"],m) for m in METHODS},
                hosts={g:{m:score(group,m) for m in METHODS} for g,group in r["hosts"].items()})


if __name__=="__main__":
    print(json.dumps(summary(load()),sort_keys=True))

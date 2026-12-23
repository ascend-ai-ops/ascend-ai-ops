"""Replay the development, holdout, withdrawal and fresh calibration trials."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from alarm_review import require
from capacity_archive import replay
from capacity_revert import HELD,verify
from capacity_search import DEVELOPMENT

REUSED = ("51423086103","49c27a45c793250c249ea2169e852ce3cadabd59",
          "92ef917ef7302f6793f3dca2d696e00adeb74209a1c44e71d0ee20ccbe97e26b")
ROTATED = ("51423744602","4e13c9d1d1e8321fff6b8fa4b6258c80a8972f8c",
           "586834e5e09fa4fd15836cf5187664f4b29c834214addc75d9bcf1f6999e2781")
RESTORED = ("51422320073","ac3eaa32fc1d2c49fac998e726a3ee98d7c4d452",
            "638bb555f5398bfb7b4a25ffe1229c2d0590ea38812ce37c46ac6c77bbbd4a02")


def restored():
    run,commit,digest = RESTORED
    raw = Path(__file__).with_name("examples").joinpath("return-"+run+".json").read_bytes()
    require(sha256(raw).hexdigest()==digest,"changed fallback evidence")
    return verify(json.loads(raw),commit,run+"-1")


def summarize(data,multiple=1):
    groups = data["review"]["groups"]
    arms = list(next(iter(groups.values())))
    totals = {}
    for arm in arms:
        cost = Counter()
        for rows in groups.values():
            cost.update(rows[arm])
        require(cost["windows"]==16*multiple and cost["updates"]==24*multiple and cost["billed"]==56*multiple and
                cost["recoveries"]==12*multiple,"incomplete trial")
        totals[arm] = dict(cost,first_ms=round(cost["first_ns"]/(12e6*multiple),1))
    require(len({(x["batches"],x["priority"]) for x in totals.values()})==1,"different service demand")
    return totals


def control_stalls(data):
    from capacity_plan import MS,design
    from capacity_cache import CACHE_ARMS
    cases = []
    for k in ("a","b"):
        site = data[k]
        for j,(case,batch) in enumerate(zip(design(site["seed"],k,CACHE_ARMS,True),site["cases"])):
            if not case["manual"]:
                continue
            for row in batch["series"]:
                cut = row["marks"]["cut"]
                arrivals = [row["start"]+off for off,c in zip(case["due"],row["calls"])
                            if c[3]-row["start"]-off>25*MS]
                if arrivals:
                    cases.append(dict(site=k,window=j,arm=row["arm"],misses=len(arrivals),
                                      first_arrival_ns=min(arrivals)-cut,
                                      control_ns=row["marks"]["released"]-cut))
    return cases


def study():
    development = replay(*DEVELOPMENT)
    held = replay(*HELD)
    reused = replay(*REUSED)
    rotated = replay(*ROTATED)
    batches = [development,held,reused,rotated]
    seeds = [d[k]["seed"] for d in batches for k in ("a","b")]
    require(len(set(seeds))==8,"reused arrivals")
    report = rotated["review"]
    return dict(stalls=control_stalls(rotated),rotation=summarize(rotated,3),cohorts=report["cohorts"],
                rotation_regressions=report["losses"],rotation_counts=report["reuse"],
                initial=summarize(development),held=summarize(held),verdict=held["review"]["review"],
                caching=summarize(reused),cache_counts=reused["review"]["reuse"],
                cache_regressions=reused["review"]["losses"],
                restored=restored(),release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2,sort_keys=True))

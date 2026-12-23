"""Reclassify the first holdout as development data before the next study."""
from hashlib import sha256
import json
import os
from pathlib import Path

from link_held_review import audit

RUN = "51285149634"
SOURCE = "ef55191568cafd124f607352848c214753de883b"


def development():
    root = Path(__file__).with_name("examples")
    raw = (root/f"link-seal-{RUN}.json").read_bytes()
    draws = {k:json.loads((root/f"held-link-{k}-{RUN}.json").read_bytes()) for k in "ab"}
    audit(raw,draws,SOURCE,RUN)
    return draws


def margins(draws):
    """Sum two observed maxima, then search a human-defined grid."""
    reserve = jitter = 0
    for sample in draws.values():
        for trial in sample["trials"]:
            for event in trial["events"]:
                edge, fast, slow = event["scenario"]
                link = event["link"]
                pos = 0
                for _,size,start,end in link["packets"]:
                    rate = slow if edge<=pos<edge+32768 else fast
                    jitter = max(jitter,end-start-(rate*size+16383)//16384)
                    pos += size
                for due,start,_,reply in link["alarms"]:
                    before = [end for _,_,_,end in link["packets"] if end<=start]
                    reserve = max(reserve,reply[-1]-max([due]+before))
    grid = list(range(5,51,5))
    choice = next((m for m in grid if m*1_000_000>=reserve+jitter),None)
    if choice is None:
        raise ValueError("no admissible margin")
    return dict(residual_ns=reserve,jitter_ns=jitter,grid_ms=grid,margin_ms=choice)


def seal(commit,run):
    result = margins(development())
    raw = Path(__file__).with_name("examples").joinpath(f"link-seal-{RUN}.json").read_bytes()
    site = json.loads(raw)["sites"]["metro"]
    choices = site["development"]
    proposed = min((r["packets"],r["policy"]) for r in choices
                   if r["bound_us"]-50000+1000*result["margin_ms"]<=200000)[1]
    return dict(schema="margin-plan-v1",source=SOURCE,commit=commit,run=run,
                base=sha256(raw).hexdigest(),rule=result,site="metro",limit_ms=340,
                original=site["envelope"],candidate=proposed,study_ms=200,hard_ms=250,
                extra_lane=False,release=False)


if __name__=="__main__":
    plan = seal(os.environ["GITHUB_SHA"],os.environ["GITHUB_RUN_ID"])
    Path("link-seal.json").write_text(json.dumps(plan))
    print(plan)

"""Freeze two method outputs before sampling a new site profile."""
from hashlib import sha256
import json
import os
from pathlib import Path
from burst_review import audit

SOURCE = "e05541789097c1c2182ec284ec8473aacb1721ac"
BASE_DIGEST = "2cc8d67d070cd4117e7eb5bbcebad83bd3eb434098db7dc092925c93667161dd"
# External lab assumptions, expressed as service milliseconds per 16 KiB.
SITES = {"edge":140, "metro":340, "congested":560}
POLICIES = {"small":4096, "feedback":16384, "capped":8192}


def seal():
    raw = Path(__file__).with_name("examples").joinpath("burst-51283840305.json").read_bytes()
    if sha256(raw).hexdigest()!=BASE_DIGEST:
        raise ValueError("unknown development evidence")
    stats = audit(json.loads(raw),SOURCE)["results"]
    proposals = {}
    for site,limit in SITES.items():
        rows = []
        for name,cap in POLICIES.items():
            history = [stats[f"{i}-{name}"] for i in range(2)]
            rows.append(dict(policy=name,packets=sum(t["data_packets"] for t in history),
                             late=sum(t["alarm_late"] for t in history),
                             bound_us=limit*1000*cap//16384+50_000))
        def select(allowed):
            eligible = [(r["packets"],r["policy"]) for r in rows if allowed(r)]
            return min(eligible)[1] if eligible else "hold"
        proposals[site] = dict(limit_ms=limit,development=rows,
            historical=select(lambda r:r["late"]==0),
            envelope=select(lambda r:r["bound_us"]<=200_000))
    return dict(schema="link-seal-v1",source=SOURCE,digest=BASE_DIGEST,
                alarm_limit_ms=250,study_target_ms=200,guard_ms=50,extra_lane=False,
                sites=proposals,release=False)


if __name__=="__main__":
    result = dict(seal(),commit=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"])
    Path("link-seal.json").write_text(json.dumps(result))
    print(result["sites"])

"""Recompute paired restore timings without candidate code or checkpoints."""
from statistics import median
from alarm_review import require,same


def score(receipt):
    data = receipt["comparison"]
    trials = data["trials"]
    sequence = ["full","direct","direct","full","direct","full","full","direct"]
    require([t["method"] for t in trials]==sequence,"unpaired restore")
    require(data["denied"]==dict(reset="restore mismatch: adam",rate="restore mismatch: adam",
                                 rng="restore mismatch: rng"),"missing negative restore tests")
    for row in trials:
        require(same(row["rows"],receipt["rows"]),"different restoration")
        require(len(row["elapsed"])==len(row["loaded"])==2 and
                all(type(n) is int and n>0 for n in row["elapsed"]+row["loaded"])
                and all(x<y for x,y in zip(row["loaded"],row["elapsed"])),"restore measurement")
    require(sum(t["elapsed"][0] for t in trials)+receipt["elapsed"][0]<receipt["container_ns"],
            "overlapping timings")
    pairs = [{r["method"]:r["elapsed"] for r in trials[i:i+2]} for i in range(0,8,2)]
    wins = sum(all(5*a<=4*b for a,b in zip(p["direct"],p["full"])) for p in pairs)
    worse = sum(any(10*a>11*b for a,b in zip(p["direct"],p["full"])) for p in pairs)
    times = {k:[median(p[k][i] for p in pairs) for i in range(2)] for k in ("full","direct")}
    return dict(median_ns=times,wins=wins,regressions=worse,qualifies=wins>=3 and not worse)

"""Frozen shadow policies. No placement grants or production lease changes."""
from alarm_review import require
from attention_plan import ENGINES,reasons
from forecast_review import fits

POOLS = ("shared","apart")
METHODS = ("home","overflow","joint")
RESIDENT_MIN = 60
KEEP_PERCENT = 90


def origin(label):
    return "shared" if label in ("A","D") else "apart"


def layout(label,held):
    return POOLS[::-1] if (label in ("C","D"))!=held else POOLS


def partition(ids):
    require(len(ids)==4 and ids==sorted(set(ids)),"expected four visible logical CPUs")
    return {"shared":ids[:2],"apart":ids[2:]}


def options(rows,arm):
    """Apply order-specific criteria, then check the other tenant against its separate-pool control."""
    out = {}
    for pool in POOLS:
        base = rows[pool]["last"][arm]
        for engine in ENGINES:
            r = rows[pool][engine][arm]
            other = rows["apart"][engine][arm]["resident"]
            floor = max(RESIDENT_MIN,(KEEP_PERCENT*other+99)//100)
            ok = fits(r) if engine=="last" else not reasons(base,r)
            out[pool+"/"+engine] = dict(pool=pool,engine=engine,order_ok=ok,resident=r["resident"],
                                        resident_ok=r["resident"]>=floor,minimum=floor,
                                        duration=r["duration_ns"],steps=r["steps"])
    return out


def propose(home,choices,allow):
    eligible = [k for k,v in choices.items() if v["pool"] in allow and v["order_ok"] and v["resident_ok"]]
    local = [k for k in eligible if choices[k]["pool"]==home]
    def fastest(keys):
        return min(keys,key=lambda k:(choices[k]["duration"],k),default=None)
    return dict(home=fastest(local),overflow=fastest(local or eligible),joint=fastest(eligible))


def plan(rows,label):
    return {arm:propose(origin(label),options(rows,arm),POOLS) for arm in rows["shared"]["last"]}

"""One precommitted choice per queue path. All decisions are read-only."""
from alarm_review import require
from clock_review import DEADLINE
from forecast_review import fits,CONTRACT
from quota_cadence_review import vote

RAY = "d769197d053557a769ddb9cb628a9f2636149f16"
SEED = 2958160896866886
ENGINES = ("last","table")
METHODS = ("plain","reserve")
TTL_NS = 180_000_000_000


def sequence(label,held):
    require(label in tuple("ABCD"),"unknown host")
    return ENGINES[::-1] if (label in ("B","D"))!=held else ENGINES


def pressure(r):
    # Add half the measured compute and two fifths of runnable wait as a sensitivity test.
    return 10*r["duration_ns"]+5*r["cpu_ns"]+4*r["infer"]["wait_ns"]


def reasons(base,candidate):
    veto = vote(base,candidate)
    if candidate["steps"]<CONTRACT["minimum_steps"]:
        veto.append("floor")
    if 10*candidate["cpu_ns"]>9*base["cpu_ns"]:
        veto.append("compute")
    return veto


def propose(base,candidate):
    available = []
    if fits(base):
        available.append("last")
    if not reasons(base,candidate):
        available.append("table")
    rows = dict(last=base,table=candidate)
    robust = [m for m in available if pressure(rows[m])<=10*DEADLINE]
    return dict(plain=min(available,key=lambda m:rows[m]["duration_ns"],default=None),
                reserve=min(robust,key=lambda m:pressure(rows[m]),default=None))


def commit(group):
    return {arm:propose(x,group["table"][arm]) for arm,x in group["last"].items()}

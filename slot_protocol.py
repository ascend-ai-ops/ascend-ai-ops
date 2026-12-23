"""Fixed before either runner draws its return times. No site access or promotion."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random

MS = 1_000_000
SPAN = 1600*MS
ARMS = ["reuse","snapshot","reserve","yield"]
REGIMES = ["expected","early","late","short"]
# Notified and actual return times from the start of this window, in milliseconds.
PARAMS = [(650,600,700),(650,90,175),(650,940,1020),(210,130,270)]
SLO = dict(batch_ms=25,priority_ms=100,train_wait_ms=75,updates=12)


def sha(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def contract(commit,run):
    path = Path(__file__).with_name("examples")/"order-51359342491.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!="cd29e8de659aa2a2739d6d76edd40c4b847c25700df2fd731e798c30e2f531ab":
        raise ValueError("wrong reference order")
    plans = json.loads(raw)["planning"]["track"]
    # The two distinct plans must have been reviewed before training any challenger.
    if plans[5]["plans"]["deploy"]!="capacity" or plans[9]["plans"]["deploy"]["auto_apply"] is not False:
        raise ValueError("unreviewed reference")
    return dict(commit=commit,run=run,source=sha(json.loads(raw)),arms=ARMS,regimes=REGIMES,
                params=PARAMS,service=SLO,duration_ns=SPAN,rounds=2,release=False,
                first_lease_ms=900,advance_ms=100,reopen_ms=100,keep_ms=250,
                priority_stride=16,batch=64,slot_limit=1,control="reserve",fallback="reuse")


def design(seed,sample):
    rng = Random(seed)
    result = []
    for repeat in range(2):
        for index,scenario in enumerate(REGIMES):
            notice,low,high = PARAMS[index]
            arrival = rng.randint(low,high)*MS
            offset = (2*index+repeat+(2 if sample=='b' else 0))%4
            order = ARMS[offset:]+ARMS[:offset]
            due = []
            t = 0
            while t<SPAN:
                due.append(t)
                peak = t<540*MS or 950*MS<=t<1450*MS
                t += rng.randrange(1400,2100)*1000 if peak else rng.randrange(4000,6500)*1000
            result.append(dict(repeat=repeat,scenario=scenario,notice=notice*MS,arrival=arrival,
                               order=order,due=due))
    return result


def close_at(arm,notice,arrival):
    if arm=="snapshot":
        return 900*MS
    if arm=="yield" and notice>=350*MS:
        # Stop new routing at the first observed return or the forecast guard, whichever comes first.
        return min(arrival,notice-100*MS)
    return 0


if __name__=="__main__":
    import sys
    policy = contract(*sys.argv[1:])
    Path("slot-seal.json").write_text(json.dumps(policy,sort_keys=True)+"\n")
    print(sha(policy))


def bounded_first(arm, case, sample):
    return (ARMS.index(arm) + case["repeat"] + int(sample == "b")) % 2 == 0

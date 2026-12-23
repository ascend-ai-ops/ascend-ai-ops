"""Replay both the frozen workload advice and its later consequences."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from cut_review import fingerprint
from forecast_draw import predict
from forecast_review import allocation,compare,score,MS,CONTRACT
from learning_draw import LABELS
from proposal_replay import order

ROOT = Path(__file__).with_name("examples")
RUN = "51465208387"
REV = "1c11f9e2bb6737487fd6df97affb93ec3d8ee0bb"
PIN = "72afd826e35333b0c75098a5b7bf66ad92dfd9aa07da757f3208683c668c8eb8"


def load():
    def read(label):
        return json.loads((ROOT/f"forecast-{RUN}-{label}.json").read_bytes())
    return dict(read("review"),early={g:read("before-"+g) for g in LABELS},
                later={g:read("future-"+g) for g in LABELS})


def replay(d):
    require(d["rev"]==REV and d["key"]==RUN+"-1" and fingerprint(d)==PIN,"different forecast archive")
    report = compare(d["early"],d["later"],REV,d["key"])
    require(same(d["decision"],report),"changed forecast verdict")
    return report


def renewal(hosts):
    """Post-hoc only. Predict draw 2 using observations available at the end of draw 1."""
    second = []
    for host,rows in hosts.items():
        first = {r["arm"]:r for r in rows if r["draw"]==0}
        for row in rows:
            if row["draw"]!=1:
                continue
            prev = first[row["arm"]]["met"]
            second.append(dict(row,host=host,latest=prev,consecutive=prev and row["joint"]))
    return dict(totals={k:score(second,k) for k in ("joint","latest","consecutive")},
                changed=[r for r in second if r["latest"]!=r["joint"]])


def summary(report):
    def stats(rows):
        return {m:score(rows,m) for m in ("solo","joint")}
    rows = [r for group in report["hosts"].values() for r in group]
    return dict(posthoc=renewal(report["hosts"]),hosts={g:stats(group) for g,group in report["hosts"].items()},
                totals=stats(rows),by_draw=[stats([r for r in rows if r["draw"]==i]) for i in range(2)],
                late=sum(r["late"] for r in rows),protected_late=sum(r["protected_late"] for r in rows),
                feasible=sum(r["met"] for r in rows),action=report["action"],release=False)


def investigate(d,report):
    """Compare the same path over time whenever an admitted order missed its contract."""
    from learning_review import measurements
    decision = order()
    traces = []
    for g,rows in report["hosts"].items():
        failed = {r["arm"] for r in rows if r["joint"] and not r["met"]}
        if not failed:
            continue
        stages = [d["early"][g]["early"],*d["later"][g]["draws"]]
        for i,stage in enumerate(stages):
            modes = [t["receipt"]["mode"] for t in stage["trials"]]
            groups = measurements(stage,modes,decision)
            for arm in sorted(failed):
                r, = groups[arm]["free"]
                traces.append(dict(host=g,stage=i,arm=arm,timely=r["timely"],steps=r["steps"],
                                   p95_ns=r["p95_ns"],work_ns=r["cpu_ns"],burst_ns=r["duration_ns"],
                                   run_ns=r["infer"]["run_ns"],wait_ns=r["infer"]["wait_ns"],
                                   throttled=r["nr_throttled"],container_throttled_us=r["throttled_usec"]))
    return traces


def check_ray(d,root):
    sys.path.insert(0,str(root))
    from ray_ascend import workload_fit as api
    decision = order()
    for ticket in d["early"].values():
        tick = ticket["forecast"]["issued_ns"]
        actual = predict(ticket["early"],decision,api,clock=lambda:tick)
        require(same(actual,ticket),"Ray advice changed")
        for arm,v in ticket["forecast"]["arms"].items():
            host = dict(allocation(ticket["early"]),arm=arm)
            req = v["sample"]
            contract = api.Contract(**CONTRACT)
            for altered,now,reason in (
                    (dict(host,limit=host["limit"]//2),tick//MS,"different_scope"),
                    (host,req["observed_ms"]+contract.max_age_ms,"expired_or_future")):
                r = api.forecast(contract,altered,req,now)
                require(r["reason"]==reason and not r["candidate"] and not r["execution_authorized"],
                        "unexpected capacity carryover")


if __name__=="__main__":
    data = load()
    result = replay(data)
    if len(sys.argv)>1:
        check_ray(data,sys.argv[1])
    print(json.dumps(dict(summary(result),traces=investigate(data,result)),sort_keys=True))

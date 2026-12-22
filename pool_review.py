"""Review Ray logical resources, continuous service clocks and protected requests."""
import json
import re
from math import ceil
from pathlib import Path
import sys
from evening import trace

PERIOD = 50_000_000
LIMIT = 250_000_000  # synthetic end-to-end alarm budget
PHASES = ("busy","other_free","moving","resumed")
RESOURCES = ("CPU","training","online")


def ready(row, owner):
    cpu, train, online = row["free"]
    if (row["owner"] != owner or type(row["alive"]) is not bool
            or any(type(x) not in (float,int) for x in row["free"])
            or cpu not in (0,1,2) or train not in (0,1) or online != 0):
        raise ValueError("inconsistent pool or service reservation")
    return not row["alive"] and cpu >= 1 and train == 1


def audit(d, sha, *, new_epoch=3):
    if (d["commit"] != sha or d["auto_promote"] is not False or d["capacity"] != [3,1,1]
            or len(set(d["owners"])) != 4 or not all(x.isdigit() for x in d["owners"])):
        raise ValueError("wrong pool")
    service, peer, old, new = d["owners"]
    states = d["states"]
    expected = [(old,True,[0,0,0]),(old,True,[1,0,0]),(old,False,[2,1,0]),
                (new,True,[1,0,0]),(new,False,[2,1,0])]
    if len(states) != 5:
        raise ValueError("missing transition")
    for i,(row,(owner,alive,free)) in enumerate(zip(states,expected)):
        if (ready(row,owner) != (not alive) or row["alive"] != alive or row["free"] != free
                or row["peer_alive"] is not (i==0) or row["service_alive"] is not True
                or (i and row["at"] <= states[i-1]["at"])):
            raise ValueError("wrong transition")
    if (d["early"] != "held" or d["revoke"] != "denied" or d["stale"] != "denied"
            or d["leases"] != [[old,1,"released"],[new,new_epoch,"released"]]
            or [r[:3] for r in d["steps"]] != [[1,old,1],[2,old,1],[3,new,new_epoch],[4,new,new_epoch]]
            or len(set(r[3] for r in d["steps"])) != 4
            or d["restored"] != d["reference"] or d["reference"]["version"] != 5
            or d["reference"]["exact_matches"] != 32
            or not re.fullmatch("[a-f0-9]{64}", d["reference"]["digest"])
            or not all(re.fullmatch("[a-f0-9]{64}",r[3]) for r in d["steps"])
            or not 0 <= d["reference"]["expected_reward"] <= 1):
        raise ValueError("wrong progress")
    delays = []
    start, stop = d["window"]
    if stop != d["stop_ns"] or not 0 < start < states[0]["at"] or stop <= states[-1]["at"]:
        raise ValueError("coverage")
    if len(d["api"]) != (stop-start+PERIOD-1)//PERIOD:
        raise ValueError("missing request")
    for i,(seq,who,due,sent,begin,end,done,matches) in enumerate(d["api"]):
        if (seq != i or who != service or due != start+i*PERIOD or matches != 4
                or (i and sent < d["api"][i-1][6])
                or not due <= sent <= begin < end <= done):
            raise ValueError("invalid inference")
        delays.append(done-due)
    if any(not any(left["at"] < r[4] < right["at"] for r in d["api"])
           for left,right in zip(states,states[1:])):
        raise ValueError("missing live service between transitions")
    alarm_times = []
    ids = [r[0] for r in trace(7) if r[1:3] == ("alarm",9)]
    if len(d["alarms"]) != len(PHASES):
        raise ValueError("missing alarms")
    for i,(phase,who,due,grant,end,done,accepted,retry) in enumerate(d["alarms"]):
        if (phase != PHASES[i] or who != service or accepted != ids or retry is not False
                or not states[i]["at"] <= due <= grant < end <= done <= states[i+1]["at"]
                or end-grant >= 5_000_000_000):
            raise ValueError("alarm scope or duplicate")
        alarm_times.append(done-due)
    return dict(batches=len(delays),api_p95_ns=sorted(delays)[ceil(.95*len(delays))-1],
                api_max_ns=max(delays),alarms=2*len(alarm_times),alarm_ns=alarm_times,
                late=2*sum(t>LIMIT for t in alarm_times),
                alarm_budget_met=all(t<=LIMIT for t in alarm_times),release=False)


if __name__ == "__main__":
    print(audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2]))

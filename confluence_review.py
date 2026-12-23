"""Offline, standard-library audit. No scheduler, inference or training imports."""
from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import sys

from evening import trace
from lease_bill import Line, _match
from path_review import review as verify_frames


def require(condition, message):
    if not condition:
        raise ValueError(message)


def link_stats(link, mode, i, pid, lower, upper, arm, rate, estimate):
    size = link["bytes"]
    require(type(size) is int and 0 <= size <= 4194304, "payload size")
    phase = f"{arm}-{i}"
    quantum = 16384
    if rate is not None:
        low,high = (260,390) if i in (2,3) or (i==9 and estimate) else (20,60)
        require(type(rate) is int and rate%1_000_000==0 and low*1e6<=rate<=high*1e6,"service contract")
        if mode=="bounded" or estimate:
            quantum = max(q for q in (4096,8192,16384) if (estimate or rate)*q<=100_000_000*16384)
    packets = link["packets"]
    expected = [["D", min(quantum,size-j)] for j in range(0,size,quantum)]
    expected.insert(1 if mode!="fifo" else len(expected),["A",len(phase)])
    require([p[:2] for p in packets]==expected,"packet omission or service order")
    due = link["arrival"]
    require(packets[0][2]<=due<=packets[0][3],"arrival")
    previous = lower
    for kind, length, start, end in packets:
        minimum = 36_000_000 if rate is None else (length*rate+16383)//16384
        require(previous<=start<end and (kind=="A" or end-start>=minimum),"queue service")
        previous = end
        if kind=="A":
            tag,who,seen,total,grant,checked,decision,answer,done = link["response"]
            require(tag==phase and who==pid and total>0 and decision=="executed","alarm authorization")
            executed, ids, replay = answer
            require(ids==[r[0] for r in trace(7) if r[1:3]==("alarm",9)]
                    and replay is False,"alarm identity or repetition")
            require(end<=seen<=grant<=checked<executed<=done and checked-seen<250_000_000,
                    "stale challenge")
            previous = done
    require(previous<=link["complete"]<upper,"link completion")
    return done-due


def trial(row, commit, reference, paired=False, drift=False, burst=None):
    mode = row["mode"]
    arm = row["arm"] if paired else mode
    verify_frames(row["frames"],commit)
    frames = row["frames"]["events"]
    service,worker = row["service"],row["worker"]
    require(service.isdigit() and worker.isdigit() and worker!=service,"Ray actors")
    require(row["leases"]==[[worker,1,"released"]]*3 and row["retries"]==["denied"]*2,
            "training lease")
    require(row["restored"]==reference,"model restore")
    start,stop = row["window"]
    require(0<start<frames[0]["time_ns"] and stop==row["stop_ns"],"window")
    api = row["api"]
    require(len(api)==(stop-start+49_999_999)//50_000_000,"arrival coverage")
    delays = []
    previous = start
    for j,(seq,who,due,sent,begin,end,done,ok) in enumerate(api):
        require(seq==j and who==service and due==start+j*50_000_000 and ok==4
                and previous<=sent and due<=sent<=begin<end<=done,"API chronology or result")
        previous = done
        delays.append(done-due)
    events = row["events"]
    require(len(events)==11,"frame count")
    units, alarms, traffic = [], [], 0
    active_ns = 0
    late_frames = []
    for i, (frame,event) in enumerate(zip(frames,events)):
        lower = frame["time_ns"]
        upper = frames[i+1]["time_ns"] if i<10 else stop
        require(lower<=event["at"]<upper and event["route"]==frame["decision"].get("path"),
                "route mismatch")
        outcome = {1:"committed",2:"denied",3:"denied",10:"committed"}.get(i)
        require(event["outcome"]==outcome and event["progress"]==int(i>0)+int(i==10),"commit count")
        if i in (2,3):
            units.append(Line(f"reverse-attempt-{i-1}","blue","train-1",arm,2,worker,-1,
                              f"attempt-{i-1}"))
        kind = "checkpoint" if i in (0,1,2,9) else "replica" if i==3 else "alarm"
        link = event["link"]
        require(kind==event["kind"] and re.fullmatch("[0-9a-f]{64}",link["digest"]),"transfer type")
        boundary = event["at"]
        if kind=="checkpoint":
            begin,end,step = event["compute"]
            require(boundary<=begin<end and step==(1 if i==0 else 2),"training attempt")
            units.append(Line(f"attempt-{i}","blue","train-1",arm,step,worker,1))
            boundary = end
            active_ns += end-begin
            traffic += link["bytes"]
        else:
            require(event["compute"] is None,"training during hold or drain")
        if kind=="alarm":
            require(link["bytes"]==0 and link["digest"]==sha256(b"").hexdigest(),"write during hold")
        else:
            require(link["bytes"]>7*16384,"insufficient contention")
            require(any(link["arrival"]<r[4]<link["complete"] for r in api),"no concurrent inference")
        if kind=="replica":
            original = events[0]["link"]
            require((link["digest"],link["bytes"])==(original["digest"],original["bytes"]),
                    "wrong replica")
        estimate = None
        if drift:
            signal = dict(route="east" if i==2 else event["route"] or "maintenance",
                          epoch=1 if i<=2 else 2 if i<9 else 3,
                          at_ns=lower-(2_000_000_000 if i==3 else 50_000_000),ns_per_16k=36_000_000)
            reserve = mode=="reserve" or (mode=="validated" and i in (2,3))
            estimate = 400_000_000 if reserve else 36_000_000
            require(event["signal"]==signal and event["estimate"]==estimate,"invalid signal or rate decision")
        if burst:
            durations = burst(event,mode,i,service,boundary,upper,arm)
        else:
            durations = [link_stats(link,mode,i,service,boundary,upper,arm,
                                    event["service_ns"] if paired else None,estimate)]
        alarms.extend(durations)
        if any(t>250_000_000 for t in durations):
            late_frames.append(i)
    require(row["steps"]==[[j,worker,1,events[k]["link"]["digest"]] for j,k in ((1,0),(2,9))],
            "committed payloads")
    require(row["meter"]==[asdict(x) for x in units] and _match(row["steps"],arm,units)=="matched",
            "charge or reversal")
    return dict(api_batches=len(delays),api_p95_ms=round(sorted(delays)[ceil(.95*len(delays))-1]/1e6,3),
                api_max_ms=round(max(delays)/1e6,3),alarm_max_ms=round(max(alarms)/1e6,3),
                alarm_late=2*sum(a>250_000_000 for a in alarms),alarm_total=2*len(alarms),
                replica_ms=round((events[3]["link"]["complete"]-events[3]["link"]["arrival"])/1e6,3),
                data_packets=sum(p[0]=="D" for e in events for p in e["link"]["packets"]),
                late_frames=late_frames,
                attempts=4,charged=sum(u.units for u in units),training_bytes_per_step=traffic/2,
                compute_ms_per_step=round(active_ns/2e6,3))


def audit(data,commit):
    require(data["commit"]==commit and data["release"] is False,"wrong revision or promotion")
    ref = data["control"]
    require(ref["version"]==3 and ref["exact_matches"]==32 and 0<=ref["expected_reward"]<=1
            and re.fullmatch("[0-9a-f]{64}",ref["digest"]),"control model")
    rows = data["trials"]
    if "design" in data:
        drift = data["design"]=="rate-drift-v1"
        require(drift or data["design"]=="service-budget-v1","unknown design")
        order = ["last","validated","reserve"] if drift else ["bounded","priority"]
        schedule = [(f"{i}-{mode}",mode) for i,modes in enumerate((order,order[::-1])) for mode in modes]
        require([(r["arm"],r["mode"]) for r in rows]==schedule,"order")
        result = {r["arm"]:trial(r,commit,ref,True,drift) for r in rows}
        for left,right in zip(rows,rows[1:]):
            require(left["window"][1]<right["window"][0] and left["service"]==right["service"]
                    and left["worker"]==right["worker"],"comparison environment")
        for j,(a,b) in enumerate(zip(rows,rows[1:]),1):
            if j==len(order):
                continue
            for x,y in zip(a["events"],b["events"]):
                require(x["service_ns"]==y["service_ns"]
                        and x["link"]["bytes"]==y["link"]["bytes"],"unmatched service budget")
        candidate = "reserve" if drift else "bounded"
        protected = all(result[f"{i}-{candidate}"]["alarm_late"]==0 for i in (0,1))
        return dict(results=result,protected_met=protected,release=False)
    require([r["mode"] for r in rows]==["fifo","priority"],"policy pair")
    result = {row["mode"]:trial(row,commit,ref) for row in rows}
    first,second = rows
    require(first["window"][1]<second["window"][0] and first["service"]==second["service"]
            and first["worker"]==second["worker"],"comparison environment")
    require([e["link"]["bytes"] for e in first["events"]]==[e["link"]["bytes"] for e in second["events"]],
            "unequal transfer workload")
    return dict(results=result, protected_met=result["priority"]["alarm_late"]==0,release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2]),indent=2))

"""Independent audit of transfer pacing, ACK decisions, alarms and service cost."""
import json
from pathlib import Path
import re
import sys

from confluence_review import require, trial
from evening import trace

POLICIES = ("small","feedback","capped","separate")


def wire(sent, received, durations):
    require(len(sent)==len(received)==len(durations),"receiver coverage")
    end = 0
    for (kind,n,a,b),(kind2,m,c,d),minimum in zip(sent,received,durations):
        require((kind,n)==(kind2,m) and end<=a<=c<d<=b and d-c>=minimum,"receiver service")
        end = b


def check_link(event, mode, i, service, lower, upper, arm, limit=None, alarm_ns=2_000_000):
    link = event["link"]
    size = link["bytes"]
    packets = link["packets"]
    separate = mode=="separate" and size>0
    edge,fast,slow = event["scenario"]
    slow_min,slow_max = (310,390) if limit is None else (limit-20,limit)
    require(edge in (32768,65536) and all(type(r) is int and r%1_000_000==0 for r in (fast,slow))
            and 24e6<=fast<=48e6 and slow_min*1e6<=slow<=slow_max*1e6,"invalid pace envelope")
    first,done = link["arrival"],link["complete"]
    require(lower<=first<done<upper,"transfer window")
    require(type(size) is int and (size==0 or edge+32768<size<=4194304),"file size")
    cursor = 0
    change = None
    service_cost = []
    recent = []
    for kind,n,a,b in packets:
        require(kind=="D" and type(n) is int and first<=a<b<=done,"data chronology")
        if cursor==edge:
            change = a
        # Derive the legal quantum from the last two observed ACKs.
        allow = len(recent)==2 and all(delta*16384<=100_000_000*count for delta,count in recent)
        max_bytes = {"small":4096,"feedback":16384,"capped":8192,"separate":16384}[mode]
        amount = min(max_bytes if allow else 4096,size-cursor,16384-cursor%16384)
        require(n==amount and n>0,"noncausal packet size")
        recent = (recent+[(b-a,n)])[-2:]
        rate = slow if edge<=cursor<edge+32768 else fast
        service_cost.append((n*rate+16383)//16384)
        cursor += n
    require(cursor==size and (not size or change is not None),"data coverage")
    offsets = (10,40,120,420) if limit is None else (10,40,100,200)
    releases = [first] if not size else [first+3_000_000]+[change+v*1_000_000 for v in offsets]
    alarms = link["alarms"]
    require(len(alarms)==len(releases),"missing alarm pair")
    last = first
    controls = []
    elapsed = []
    expected_ids = [r[0] for r in trace(7) if r[1:3]==("alarm",9)]
    for j,(due,a,b,reply) in enumerate(alarms):
        tag,who,seen,total,grant,checked,decision,answer,finish = reply
        require(tag==f"{arm}-{i}-{j}" and who==service and type(total) is int and total>0
                and decision=="executed","unbound alarm")
        executed,ids,replayed = answer
        require(ids==expected_ids and replayed is False,"repeated execution or wrong alarm")
        require(due==releases[j] and max(due,last)<=a<b<=seen<=grant<=checked<executed<=finish<=done
                and checked-seen<250_000_000,"alarm chronology")
        if not separate:
            require(not any(due<=start<finish for _,_,start,_ in packets),"alarm bypass")
        elapsed.append(finish-due)
        controls.append(["A",len(tag),a,b])
        last = finish
    if separate:
        wire(packets,link["received"],service_cost)
        wire(controls,link["aux"],[alarm_ns]*len(controls))
    else:
        require(not link["aux"],"unexpected extra channel")
        seq = sorted(zip(packets+controls,service_cost+[alarm_ns]*len(controls)),key=lambda x:x[0][2])
        wire([p for p,_ in seq],link["received"],[c for _,c in seq])
    return elapsed


def audit(data,commit):
    require(data["commit"]==commit and data["release"] is False and data["design"]=="midstream-v1",
            "revision or promotion")
    ref = data["control"]
    require(ref["version"]==3 and ref["exact_matches"]==32 and 0<=ref["expected_reward"]<=1
            and re.fullmatch("[a-f0-9]{64}",ref["digest"]),"invalid reference")
    rows = data["trials"]
    schedule = [(f"{i}-{m}",m) for i,order in enumerate((POLICIES,POLICIES[::-1])) for m in order]
    require([(r["arm"],r["mode"]) for r in rows]==schedule,"missing or reordered policy")
    result = {}
    completed = 0
    for index,row in enumerate(rows):
        if index:
            previous = rows[index-1]
            require(row["service"]==previous["service"] and row["worker"]==previous["worker"]
                    and row["window"][0]>previous["window"][1],"execution continuity")
        stats = trial(row,commit,ref,paired=True,burst=check_link)
        require(stats["alarm_total"]==62,"wrong offered traffic")
        transitions = []
        overlap = 0
        for e,base in zip(row["events"],rows[index//4*4]["events"]):
            link = e["link"]
            require(e["scenario"]==base["scenario"] and link["bytes"]==base["link"]["bytes"],
                    "unequal byte service profile")
            for _,_,_,reply in link["alarms"]:
                require(reply[3]==completed+sum(r[5]<reply[2] for r in row["api"]),
                        "inconsistent actor count")
            if not link["bytes"]:
                continue
            pos = 0
            for _,n,a,b in link["packets"]:
                if pos==e["scenario"][0]:
                    transitions.append(n)
                pos += n
                overlap += sum(a<alarm[1]<b for alarm in link["alarms"])
        completed += len(row["api"])
        stats.update(first_slow_bytes=transitions,overlapping_alert_pairs=overlap,
                     extra_lane=row["mode"]=="separate")
        result[row["arm"]] = stats
    safe = [m for m in POLICIES if all(result[f"{i}-{m}"]["alarm_late"]==0 for i in (0,1))]
    return dict(results=result,met_both=safe,release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2]),indent=2))

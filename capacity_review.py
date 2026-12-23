"""Independent audit over planned arrivals, actual Ray executions and order receipts."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

from alarm_review import require,same
from capacity_plan import ARMS,LOADS,BATCH,PRIORITY,RECOVERY,SPAN,design,resolve,boundary,sha
from lease_bill import Line,match_epochs
from lease_ledger import SCOPE
from order_compat import valid,validate
from slot_review import verify_queue


def ordered(*points):
    require(all(type(i) is int and i>0 for i in points) and
            all(a<b for a,b in zip(points,points[1:])),"clock order")


def orders(row,case,host,prior,actor,when):
    service = row["service"]
    mode,manual = row["mode"],case["manual"]
    marks = row["marks"]
    begin,cut = row["start"],marks["cut"]
    ordered(begin,marks["decide"],cut,marks["released"],service["begin"],service["end"],
            marks["returned"],row["done"])
    require(marks["decide"]>=begin+when and cut>=begin+case["cut"] and
            row["done"]>=begin+SPAN,"scheduled control events")
    expected = host["baseline"]
    spent = held = 0
    if mode in ("demand","cached"):
        require(row["screen"] is None and "screened" not in marks,"unexpected early screening")
        screen = service.get("late")
        hit = mode=="cached" and not manual and service["cache"][2]
        require((screen is None)==(manual or hit),"demand calibration")
        if screen:
            ordered(service["begin"],screen[0],screen[1],service["grant"])
    else:
        screen = row["screen"]
        require("late" not in service,"duplicate calibration")
        ordered(marks["decide"],screen[0],screen[1],service["begin"])
        ordered(screen[1],marks["screened"],row["done"])
        if mode=="reserve":
            held = max(0,cut-screen[1])
    if screen:
        require(screen[3]==sha(expected) and type(screen[2]) is int and screen[2]>0,"calibration")
        spent = screen[2]
    steps = row["steps"]
    leases = [["previous",1,"released"]]
    ids = [["previous",1]]*2
    first = 0
    if manual:
        require(set(service)=={"before","after","begin","end","denied"} and
                same(service["before"],["v2",1,"manual",2,0]) and
                same(service["after"],service["before"]),"manual control")
        ordered(service["begin"],service["denied"],service["end"])
    else:
        require(same(service["before"],["v1",1,"awaiting_transfer",2,0]) and
                same(service["after"],["v1",1,"auto",3,0]) and "denied" not in service,"authorization")
        leases.append([actor,3,"released"])
        ids += [[actor,3]]*2
        rec,reads = service["commits"],service["rows"]
        require(len(rec)==2 and len(reads)==3 and len(steps)==4,"missing progress")
        for i,(n,t,digest,state) in enumerate(reads,2):
            require(n==i and digest==steps[i-1][3] and state==sha(expected[i-1]),"checkpoint")
        require(all(n==j and [out,repeat]==["committed","duplicate"]
                    for j,(n,t,out,repeat) in enumerate(rec,3)),"commit")
        ordered(service["begin"],service["grant"],reads[0][1],rec[0][1],reads[1][1],
                rec[1][1],reads[2][1],service["end"])
        first = rec[0][1]-(begin+case["cut"])
    require(same(leases,row["leases"]) and len(steps)==len(ids) and
            [s[3] for s in steps[:2]]==prior and len({s[3] for s in steps})==len(ids),"lease ledger")
    lines = []
    for i,(who,epoch) in enumerate(ids,1):
        require(same(steps[i-1][:3],[i,who,epoch]) and valid(steps[i-1][3]),"step ownership")
        lines.append(dict(line=asdict(Line("step-"+str(i),*SCOPE,row["key"],i,who,1)),epoch=epoch))
    meter = row["meter"]
    require(same(meter,lines+[lines[-1]]) and row["balance"]==["pending","matched","matched"]==
            [match_epochs(steps,leases,row["key"],meter[:n]) for n in (len(ids)-1,len(ids),len(ids)+1)],
            "invoice mismatch")
    return Counter(windows=1,billed=len(ids),updates=len(ids)-2,first_ns=first,
                   recoveries=int(not manual),late=int(first>RECOVERY),idle_ns=held,screen_cpu_ns=spent,
                   wasted_cpu_ns=spent if manual else 0)


def inference(row,case,workers,serve_until=None):
    calls,admit = row["calls"],row["admissions"]
    require(len(calls)==len(admit)==len(case["due"]),"missing requests")
    begin,marks,mode = row["start"],row["marks"],row["mode"]
    online,extra = workers
    result = Counter(batches=len(calls))
    timeline = []
    last = begin
    for i,((sent,worker,start,end,correct),at,offset) in enumerate(zip(calls,admit,case["due"])):
        ordered(sent,start,end,row["done"])
        require(worker in workers and correct==64 and type(at) is int and
                begin+offset<=at<=sent and last<=at,"request timing or result")
        last = at
        if worker==extra:
            enabled = at<(serve_until or marks["cut"]) and (mode in ("demand","cached") or at<marks["decide"] or
                        (mode=="screen" and at>=marks["screened"]))
            require(i%2 and sent==at and (enabled or at>=marks["returned"]),"replica unavailable")
            timeline.append((start,end))
            result["extra"] += 1
        elapsed = end-begin-offset
        result["miss"] += elapsed>BATCH
        result["priority"] += i%16==0
        result["urgent_miss"] += i%16==0 and elapsed>PRIORITY
        result["before_miss"] += elapsed>BATCH and offset<case["cut"]
    event = row["service"]
    timeline.append((event["begin"],event["end"]))
    if row["screen"]:
        timeline.append(tuple(row["screen"][:2]))
    timeline.sort()
    require(all(a[1]<=b[0] for a,b in zip(timeline,timeline[1:])),"double booked slot")
    verify_queue(dict(admissions=admit,calls=[[s,int(w==extra),a,b,c] for s,w,a,b,c in calls]))
    return result


def audit(raw,site,commit,trial,arms=ARMS,rules=None,rotate=False):
    require(raw["commit"]==commit and raw["trial"]==trial and raw["site"]==site and
            raw["runtime"]=="2.56.0" and raw["free"]==0 and raw["cpu"]=="200000 100000" and
            raw["release"] is False,"execution budget")
    host = raw["host"]
    validate(host)
    actors = [x[0] for x in raw["workers"]]
    require(len(actors)==len(set(actors))==2 and all(a.isdigit() for a in actors) and
            same(raw["workers"][0][1],raw["workers"][1][1]) and
            raw["workers"][0][1]["exact_matches"]==32,"replicas")
    stall = arms==["inline","offload","serve"]
    if stall:
        from control_wait import schedules
        cases = list(schedules(raw["seed"],site))
    else:
        cases = list(design(raw["seed"],site,arms,rotate))
    require(len(cases)==len(raw["cases"]),"trial count")
    results = []
    last = 0
    for j,(case,rows) in enumerate(zip(cases,raw["cases"])):
        require(rows["input"]==sha(case) and [r["arm"] for r in rows["series"]]==list(case["order"]),
                "input or order")
        arm_results = {}
        for row in rows["series"]:
            arm = row["arm"]
            rule = "demand" if stall else arm
            require(row["key"]==f"{trial}/{site}/{j}/{arm}" and last<row["start"] and
                    row["mode"]==resolve(rule,rules,[t for t in case["due"] if t<boundary(rule,rules)]),"policy or timeline")
            last = row["done"]
            stats = orders(row,case,host,raw["prior"],actors[1],boundary(rule,rules))
            switch = row["marks"]["drain"] if stall and arm=="serve" else None
            stats.update(inference(row,case,actors,switch))
            if stall:
                from control_wait import check
                stats.update(check(row,case))
            if rules:
                from capacity_search import GOALS,loss
                for goal in GOALS:
                    stats[goal+"_loss"] = loss(dict(misses=stats["miss"],offered=stats["batches"],
                        late=stats["late"],preparation=stats["screen_cpu_ns"]+stats["idle_ns"]),goal)
            arm_results[arm] = stats
        results.append((case["delay"] if stall else case["load"],arm_results))
    return results


def compare(data,commit,trial):
    require(data["a"]["host"]["boot"]!=data["b"]["host"]["boot"] and
            data["a"]["seed"]!=data["b"]["seed"],"reused host or arrivals")
    arms,rules = ARMS,{}
    from capacity_cache import CACHE_ARMS,TTL,verify_cache
    rotate = data["a"].get("proposals")==sha(dict(arms=CACHE_ARMS,ttl=TTL,rotation=6))
    cache = rotate or data["a"].get("proposals")==sha(dict(arms=CACHE_ARMS,ttl=TTL))
    if data["a"].get("proposals")==sha(dict(arms=["inline","offload","serve"],delays=[0,40,97,153])):
        from control_wait import report
        return report(data,commit,trial,audit)
    if cache:
        require(data["b"]["proposals"]==data["a"]["proposals"],"cache contract")
        arms = CACHE_ARMS
    elif trial!="51420613486-1" or commit!="057e8e2aa609097636bb9383f2064505e325748b":
        from capacity_search import verify_seal
        seal = verify_seal()
        require(all(data[k]["proposals"]==sha(seal) for k in ("a","b")),"policy drift")
        require(all(data[k]["seed"] not in seal["base_seeds"] for k in ("a","b")),"training data reused")
        arms,rules = seal["arms"],seal["rules"]
    groups,cohorts = {},{}
    losses = {a:[] for a in arms[1:]}
    for site in ("a","b"):
        result = audit(data[site],site,commit,trial,arms,rules,rotate)
        if rotate:
            for (load,records),case in zip(result,data[site]["cases"]):
                row = next(r for r in case["series"] if r["arm"]=="cached")
                status = "manual" if load=="manual" else ("hit" if row["service"]["cache"][2] else "miss")
                by_arm = cohorts.setdefault(load+"/"+status,{k:Counter() for k in arms})
                for arm in arms:
                    by_arm[arm].update(records[arm])
        for load in LOADS:
            key = site+"/"+load
            arm_rows = {arm:Counter() for arm in arms}
            for name,rows in result:
                if name==load:
                    for arm,stats in rows.items():
                        arm_rows[arm].update(stats)
            groups[key] = arm_rows
            for arm in losses:
                for k in ("miss","urgent_miss","late"):
                    if arm_rows[arm][k]>arm_rows["demand"][k]:
                        losses[arm].append([key,k])
    report = dict(groups=groups,losses=losses,release=False)
    if rotate:
        report["cohorts"] = cohorts
    if cache:
        report["reuse"] = {site:verify_cache(data[site]) for site in ("a","b")}
    if rules:
        from capacity_search import adjudicate
        report["review"] = adjudicate(groups)
    return report


if __name__=="__main__":
    data = {k:json.loads(Path("capacity-"+k+".json").read_bytes()) for k in ("a","b")}
    report = compare(data,*sys.argv[1:])
    Path("capacity-review.json").write_text(json.dumps(report,sort_keys=True)+"\n")
    print(json.dumps(report["losses"]))

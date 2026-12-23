"""Audit four CPU trials, from two earlier residuals to a live capacity decision."""
from collections import Counter
import json

import pressure_overlap
from delivery_turn import program
from pressure_archive import capture,TEST
from pressure_retest import blocks,derive
from slot_protocol import MS,SLO
from slot_review import need

RETEST = ("51386808304","e5ffc1d0ad39549e0ea1cc84ec033bdaecf58987","d5b3796f5c51ec722104d5e0cfc12c4215b0e2985ae704725fa7c171569a00b0")
LIVE = ("51387986483","d4b0feb60fc7c387b9ba09155c496b665909b863","43b7b349e1b3191ca27d4f502cfd446342a2249e045f2a90a2730df50aff971a")
OVERLAP = ("51388428346","0bc7729fd86d7b74bba566a5707b5885cf4b5f4c","99dfc5c6e8c231ccc58d08e8edcc88c3349836e25dd324c5d5a77af003faf106")
TURN = ("51389579695","a7b0937efda5350d6f06016fd3a9b5914f87a5c8","a21348287ab1043d2eb06e048c63ea739ab0389c1f05cd0600f225e24f8755e1")


def path(row,e):
    i = e["index"]
    due = row["begin"]+10*i*MS
    times = {k:e[k]-due for k in ("dispatch","checked","returned","enqueued","started",
                                   "writing","finished","accounted") if k in e}
    if e.get("answer"):
        times.update(compute_begin=e["answer"][1]-due,compute_end=e["answer"][2]-due)
    deadline = SLO["batch_ms" if i%16 else "priority_ms"]*MS
    points = ("dispatch","checked","compute_begin","compute_end","returned","enqueued","started","writing","finished")
    phase = next((k for k in points if k in times and times[k]>deadline),None)
    loss = phase or (e["state"] if e["state"]!="accept" else None)
    return dict(index=i,elapsed_ns=times,outcome=e["state"],first_late=loss)


def residuals(cases,rows,candidate,parent):
    paired = {}
    for g,(case,row) in enumerate(zip(cases,rows),1):
        paired.setdefault(case["block"],{})[case["mode"]] = (g,case,row)
    for group in paired.values():
        g,case,new = group[candidate]
        reference,_,old = group[parent]
        for first,second in zip(old["events"],new["events"]):
            change = path(new,second)
            if change["first_late"] and not path(old,first)["first_late"]:
                yield dict(change,window=g,baseline=reference,label=case["stratum"])


def overview(report):
    need(report["billable"]==report["totals"]["offered"] and
         report["recovered"]==report["retries"] and report["release"] is False,"unbalanced transfer")
    return dict(orders=report["billable"],recovered=report["recovered"],updates=report["totals"]["updates"],
                misses=report["original_misses"],modes={k:dict(timely=c["accept"]-c["late"],
                ordinary=c["ordinary_missed"],priority=c["priority_missed"],train_late=c["train_late"],
                offered=c["offered"],diverted=c["diverted"],borrowed=c.get("borrowed",0))
                for k,c in report["modes"].items()})


def repeat():
    fixed,s,_,_,report = capture(RETEST,"retest")
    need(derive(capture(TEST,"confirmed")[1])==fixed["plan"],"different prior questions")
    cases = list(blocks(s["seed"],fixed))
    added = list(residuals(cases,s["records"],"adaptive","shared"))
    targets = Counter()
    for case,row in zip(cases,s["records"]):
        if case["mode"]!="adaptive" or case["target"]==16:
            continue
        item = path(row,row["events"][case["target"]])
        targets[case["stratum"]] += int(bool(item["first_late"]))
    return dict(overview(report),targets=targets,added=added,reviews=report["reviews"])


def stress():
    _,s,_,_,report = capture(OVERLAP,"overlap")
    cases = list(pressure_overlap.blocks(s["seed"]))
    new = [e for e in residuals(cases,s["records"],"borrow","adaptive") if e["index"]%16==0]
    both,second = 0,0
    for c,row in zip(cases,s["records"]):
        if c["mode"]=="borrow" and c["second_ms"]:
            first,other = row["events"][c["at"]:c["at"]+2]
            arrived = row["events"][16]["enqueued"]
            second += int(other["lane"]=="priority")
            both += int(first["lane"]!=other["lane"] and
                        max(first["started"],other["started"])<=arrived<min(first["released"],other["released"]))
    return dict(overview(report),second_diverted=second,both_busy=both,priority_losses=new,
                reviews=report["reviews"],injected_second=report["totals"]["second_holds"])


def monitor(key=LIVE,profile="live"):
    _,source,_,_,report = capture(key,profile)
    timeline = []
    for n,row in enumerate(source["records"],1):
        p = row["frame"]
        lost = [path(row,e) for e in row["events"] if e["index"]%16==0]
        timeline.append(dict(window=n,up=p["up"],free=p["probe"]["free"],prior=p["probe"]["prior"],
                            choice=row["routing"],diverted=sum(e.get("lane")=="priority" for e in row["events"]),
                            lost=[x for x in lost if x["first_late"]]))
    cost = {}
    if profile=="turn":
        for (scenario,settings),row in zip(program(True),source["records"]):
            if not settings:
                continue
            a,b = row["events"][15:17]
            need(a["lane"]==b["lane"]=="normal" and a["writer_id"]==b["writer_id"]
                 and a["limit"]==b["limit"]==row["begin"]+195*MS,"different authority or writer")
            label = ("expired" if scenario==6 else "busy")+("/slow" if settings["ms"] else "/clear")
            name = "turn" if settings["turn"] else "shared"
            cost.setdefault(label,{}).setdefault(name,[]).append(
                dict(reverse=settings["reverse"],swapped=b["enqueued"]<a["enqueued"],
                     ordinary_ns=a["finished"]-row["begin"]-150*MS,
                     accepted=a["state"]=="accept",protected_ns=b["finished"]-row["begin"]-160*MS,
                     served=b["state"]=="accept"))
    return dict(overview(report),timeline=timeline,transitions=report["transitions"],
                turn=report.get("turn"),cost=cost)


if __name__=="__main__":
    print(json.dumps(dict(retest=repeat(),live=monitor(),stress=stress(),restricted=monitor(TURN,"turn"),
                          release=False),indent=2))

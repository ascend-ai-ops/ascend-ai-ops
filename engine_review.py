"""Replay command truth, version changes and dispatch limits without loading either runtime."""
from bisect import bisect_left
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import sys

from engine_path import AT,BUDGET_MS,MODELS,PATHS,expected,schedule,seal,versions
from slot_protocol import MS,SLO,sha
from slot_review import header,integer,need,one

reference = lru_cache(32)(expected)


def catalog(raw):
    weights = []
    for worker,entry in zip(raw["workers"],raw["catalogs"]):
        integer(entry["setup_ns"])
        need(entry["pid"]==worker[0] and entry["ort"]=="1.22.1" and entry["width"]==[64,4],
             "runtime provenance")
        manifests = entry["versions"]
        need(set(manifests)==set(MODELS),"missing model")
        for manifest in manifests.values():
            need(set(manifest["graphs"])=={"64","128"} and all(
                re.fullmatch("[0-9a-f]{64}",s) for s in [manifest["weights"],*manifest["graphs"].values()]),
                "engine identity")
        weights.append([manifests[m]["weights"] for m in MODELS])
    need(len(raw["catalogs"])==len(weights)==2 and weights[0]==weights[1]
         and len(set(weights[0]))==2,"worker weights")
    return weights[0]


def transitions(case,row,generation):
    routes = versions(row["path"])
    changes = row["changes"]
    need(len(changes)==len(routes)-1,"probe count")
    serving = "@serve@" in row.get("treatment","")
    prior = row["begin"]
    for phase,(i,sent,start,done,changed,result) in enumerate(changes):
        integer(sent,start,done,changed)
        timed = phase==1 and row.get("treatment","").endswith("@timer")
        due = AT[phase] if timed else case["due"][i]
        need(i==bisect_left(case["due"],AT[phase]) and prior<sent
             and row["begin"]+due<=sent<=start<done<=changed
             and (done if serving and phase==0 else changed)<=row["admissions"][i]
             and row["admissions"][i-1]<=sent and result==expected(0,phase==1),"probe evidence")
        prior = changed
    first = [None]*len(routes)
    drains = [0]*len(changes)
    active = 0
    durations = []
    for i,call in enumerate(row["calls"]):
        sent,actor,start,done,correct,index,gen,epoch,key,checksum = call
        need(index==i and gen==generation and checksum==reference(i%32) and correct==64,
             "incorrect command or window")
        phase = sum(sent>=x[4] for x in changes)
        need(epoch==phase and key==routes[phase],"stale runtime")
        for j,change in enumerate(changes):
            blocked_until = change[3] if serving and j==0 else change[4]
            need(not change[1]<=sent<blocked_until,"dispatch during probe")
            if sent<change[4]<done:
                drains[j] += 1
            if actor==0:
                need(done<=change[2] or start>=change[3],"probe overlapped primary")
        first[phase] = min(first[phase] or done,done)
        active += int(epoch==1)
        durations.append(done-row["begin"]-case["due"][i])
    need(all(first),"unexercised phase")
    return dict(candidate=active,drains=drains,
                probe_ns=[x[4]-x[1] for x in changes],
                first_ns=[first[k+1]-row["begin"]-AT[k] for k in range(len(changes))],
                ordinary=sum(i%16!=0 and t>SLO["batch_ms"]*MS for i,t in enumerate(durations)),
                p95=sorted(durations)[ceil(len(durations)*.95)-1])


def audit(raw,fixed,sample,recovery=False):
    base = header(raw,fixed,sample)
    weights = catalog(raw)
    replica = sha(raw["catalogs"][1]["versions"])
    scenarios = schedule
    label = "path"
    if recovery:
        from engine_restart import restart_schedule
        from engine_recovery_review import check_journal
        scenarios,label = restart_schedule,"treatment"
        if "quiet_ns" in fixed:
            from engine_idle import idle_schedule
            scenarios = idle_schedule
    blocks = list(scenarios(raw["seed"],sample))
    need(len(raw["rows"])==len(blocks)==8,"incomplete schedule")
    previous = generation = 0
    records = []
    for block,case in zip(raw["rows"],blocks):
        trials = block["trials"]
        need(sha(case)==block["input"] and [x[label] for x in trials]==case["order"],"unmatched block")
        need(len({sha(t["training"]["result"]) for t in trials})==1,"training drift")
        for row in trials:
            generation += 1
            need(("treatment" in row)==recovery and ("journal" in row)==recovery,"unexpected controller")
            need(row["arm"]=="reserve" and row["merge_limit"]==2 and
                 row["prioritize"] is (case["shape"]=="burst") and len(row["ready"])==2
                 and previous<min(row["ready"])<=max(row["ready"])<row["begin"],"window isolation")
            previous = row["finish"]
            stats = one(case,dict(row,calls=[c[:5] for c in row["calls"]]),base,replica)
            stats.update(transitions(case,row,generation))
            stats.update(path=row["path"],shape=case["shape"],scenario=case["scenario"],
                         overlap=sum(c[2]<row["training"]["end"] and row["training"]["start"]<c[3]
                                     for c in row["calls"]))
            if recovery:
                check_journal(row,fixed,sample,raw["seed"],generation)
                stats.update(treatment=row["treatment"])
                if "quiet_ns" in fixed:
                    i,sent,_,_,changed,_ = row["changes"][1]
                    start = row["begin"]
                    approval = row["journal"]["events"][0]
                    need(approval["end"]-approval["begin"]>=fixed["approval_ms"]*MS,"delay not applied")
                    stats.update(during=sum(approval["begin"]<=c[2]<c[3]<=approval["end"] and c[7]==0
                                            for c in row["calls"]),wakeup=sent-start-AT[1],restored=changed-start-AT[1],
                                 next_request=case["due"][i]-AT[1],
                                 resumed=row["calls"][i][3]-start-case["due"][i])
            records.append(stats)
    return weights,records


def summarize(rows):
    result = {}
    for path in PATHS:
        result[path] = {}
        for shape in ("paced","burst"):
            selected = [r for r in rows if r["path"]==path and r["shape"]==shape]
            need(len(selected)==4,"missing cell")
            stats = {k:sum(x[k] for x in selected) for k in
                     ("offered","ordinary","miss","priority","updates","replica","candidate","overlap")}
            stats["max_wait"] = max(x["wait"] for x in selected)
            stats["p95_median"] = median(x["p95"] for x in selected)
            stats["max_probe"] = max((t for x in selected for t in x["probe_ns"]),default=0)
            stats["max_restore"] = max((x["first_ns"][1] for x in selected if x["first_ns"]),default=0)
            stats["max_switch"] = max((x["first_ns"][0] for x in selected if x["first_ns"]),default=0)
            stats["in_flight"] = sum(sum(x["drains"]) for x in selected)
            stats["overlap_windows"] = sum(x["overlap"]>0 for x in selected)
            result[path][shape] = stats
    return result


def decision(sites,path):
    base = versions(path)[0].split("-")[0]+"-torch"
    reasons = []
    improved = False
    for sample,table in sites.items():
        for shape,row in table[path].items():
            control = table[base][shape]
            prefix = sample+"/"+shape+"/"
            if row["priority"]:
                reasons.append(prefix+"priority")
            if row["max_wait"]>SLO["train_wait_ms"]*MS or row["updates"]!=4*SLO["updates"]:
                reasons.append(prefix+"training")
            if not row["overlap"] or not row["replica"]:
                reasons.append(prefix+"missing exposure")
            if max(row["max_switch"],row["max_restore"])>BUDGET_MS*MS:
                reasons.append(prefix+"transition")
            if row["ordinary"]>control["ordinary"] or row["miss"]>control["miss"]:
                reasons.append(prefix+"service")
            improved |= row["ordinary"]<control["ordinary"] or row["miss"]<control["miss"]
    if not improved:
        reasons.append("no strict gain")
    return dict(status="reject" if reasons else "review",reasons=reasons,restore=base)


def compare(a,b,fixed,commit,run):
    need(sha(fixed)==sha(seal(commit,run)) and a["seed"]!=b["seed"],"policy or draw")
    wa,ra = audit(a,fixed,"a")
    wb,rb = audit(b,fixed,"b")
    # Host math may differ. Only compare backends with the exact same local weights.
    sites = dict(a=summarize(ra),b=summarize(rb))
    return dict(windows=len(ra)+len(rb),sites=sites,equal_cross_host_weights=wa==wb,
                decisions={k:decision(sites,k) for k in PATHS if not k.endswith("-torch")},release=False)


if __name__=="__main__":
    def read(name):
        return json.loads(Path("slot-"+name+".json").read_bytes())
    print(json.dumps(compare(read("a"),read("b"),read("seal"),*sys.argv[1:]),indent=2))

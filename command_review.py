"""Audit prediction reuse per identity, then compare both service and learning commitments."""
from itertools import product
import json
from pathlib import Path
import sys

from alarm_review import require,same
from clock_review import END,p95
from holdout import schedule
from holdout_review import measure
from matrix_review import CELLS,admission

GROUPS = {"A":["direct","reuse"],"B":["reuse","direct"]}


ROTATION = {"A":["direct","reuse","native"],"B":["reuse","native","direct"],"C":["native","direct","reuse"]}


CONTROL = {g:["again" if arm=="reuse" else arm for arm in seq] for g,seq in ROTATION.items()}


def check_trace(items,events,records,mode):
    pending = {}
    hits,cpu = 0,0
    latency = []
    require(len(items)==len(events)==len(records) and mode in ROTATION["A"],"short trace")
    for index,((due,rid,chunk,retry),row,rec) in enumerate(zip(items,events,records)):
        checked,source,size,cost = row
        require(all(type(v)==int for v in row) and rec[1]<=checked<=rec[2]
                and 0<cost<=rec[2]-rec[1]+100_000,"missing processor or time evidence")
        expected = -1
        if mode!="direct":
            prior = pending.pop((rid%2,rid),None)
            if retry:
                if prior and rid%5!=0 and prior[2]==chunk and checked<prior[1]+20_000_000:
                    expected = prior[0]
            elif checked<due+20_000_000:
                pending[rid%2,rid] = (index,due,chunk)
                if len(pending)>8:
                    del pending[next(iter(pending))]
        require(source==expected and size==len(pending),"stale or cross-scope hit")
        if source>=0:
            require(same(rec[3],records[source][3]),"hit returned a different prediction")
            hits += 1
        latency.append(rec[2]-due)
        cpu += cost
    return dict(hits=hits,calls=len(items)-hits,thread_ns=cpu,p95_ns=p95(latency))


def compare(samples,rev,key,*,rotation=False,control=False):
    groups = CONTROL if control else ROTATION if rotation else GROUPS
    require(set(samples)==set(groups),"missing host")
    hosts,seeds = set(),set()
    summary,veto = {},[]
    for group,sequence in groups.items():
        d = samples[group]
        seed = d["seed"]
        require(type(seed)==int and 0<=seed<2**52 and seed not in seeds
                and d["rev"]==rev and d["key"]==key and d["group"]==group
                and d["boot"] not in hosts and len(d["boot"])==64 and len(d["trials"])==len(sequence),
                "scope or duplicate host")
        hosts.add(d["boot"])
        seeds.add(seed)
        items = schedule(seed,"retry")
        seen = {}
        previous = 0
        result = summary[group] = {}
        for trial,mode in zip(d["trials"],sequence):
            r = trial["receipt"]
            begin,stop = trial["begin"],trial["stop"]
            require(previous<begin<r["begin"]<r["end"]<stop and 4*END<=stop-begin<=100_000_000_000
                    and 0<trial["peak"]<=r["limit"]==4*2**30 and r["quota"]=="10000 10000"
                    and r["torch"]=="2.7.1+cpu" and r["ort"]=="1.22.1" and r["commit"]==rev
                    and r["seed"]==seed and r["mode"]==mode and r["gc_mode"]=="buffer"
                    and r["cpus"] and r["cpus"]==d["trials"][0]["receipt"]["cpus"]
                    and r["admission"]==admission() and r["auto_promote"] is False,
                    "wrong runtime, quota or budget")
            previous = stop
            expected = [[a,b+4,c+8,16] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
            require(r["rows"]==expected and len(r["runs"])==len(r["events"])==4,"wrong workload")
            metrics = {}
            end = r["begin"]
            for cell,window,trace in zip(CELLS if seed%2 else CELLS[::-1],r["runs"],r["events"]):
                model,engine = cell
                require([window["model"],window["engine"]]==list(cell)
                        and window["start"]>end,"runtime assignment")
                for role,stamp in (("trainer",window["initial"]),(model,window["checkpoint"])):
                    require(stamp and seen.setdefault(role,stamp)==stamp,"changed model or training start")
                measurements = measure(window,items)
                records = window["records"]
                end = window["start"]+max(records[-1][2],window["training"]["updates"][-1][1])
                require(end<r["end"],"truncated training or service")
                metrics[model+"-"+engine] = dict(**measurements,**check_trace(items,trace,records,"direct" if mode=="again" else mode))
            require(len(set(seen.values()))>=2,"collapsed model assignment")
            result[mode] = dict(metrics=metrics,elapsed=stop-begin,peak=trial["peak"])
            if rotation:
                probe = r["probe"]
                require(same([row[:2] for row in probe],[[k,4000] for k in (False,True,True,False)])
                        and all(len(row)==3 and type(row[2])==int and row[2]>0 for row in probe),
                        "missing key measurements")
                result[mode]["probe"] = probe
        if control:
            continue
        for variant in (("reuse","native") if rotation else ("reuse",)):
            base,new = result["direct"],result[variant]
            for name,row in new["metrics"].items():
                orig = base["metrics"][name]
                gates = {"predictions":row["calls"]<orig["calls"],
                         "cpu":row["thread_ns"]*10<=orig["thread_ns"]*9,
                         "protected":set(orig["protected"])<=set(row["protected"]),
                         "timely":row["timely"]>=orig["timely"],
                         "latency":row["p95_ns"]<=20_000_000,
                         "learning":row["steps"]*10>=orig["steps"]*9 and orig["matches"]==row["matches"]==32}
                for reason,ok in gates.items():
                    if not ok:
                        veto.append([group,variant,name,reason] if rotation else [group,name,reason])
            for resource in ("elapsed","peak"):
                if new[resource]*10>base[resource]*11:
                    veto.append([group,variant,"all",resource] if rotation else [group,"all",resource])
    return dict(hosts=summary,veto=veto,retest=not veto,release=False)


def rotated(samples,rev,key):
    from retry_delivery import audit
    result = compare(samples,rev,key,rotation=True)
    delivered = audit(dict(samples=samples,rev=rev,key=key,decision=result),rotation=True)
    result["delivery"] = delivered
    failures = result["veto"]+delivered["additional_veto"]
    result["retest"] = not failures
    result["next"] = {variant:{cell:"direct" if any(v==variant and name in (cell,"all")
                     for _,v,name,_ in failures) else "repeat" for cell in result["hosts"]["A"]["direct"]["metrics"]}
                     for variant in ("reuse","native")}
    return result


if __name__=="__main__":
    rev,key = sys.argv[1:]
    samples = {g:json.loads(Path("commands-"+g+".json").read_bytes()) for g in ROTATION}
    result = rotated(samples,rev,key)
    print(json.dumps(result["next"],sort_keys=True))
    Path("command-review.json").write_text(json.dumps(result,sort_keys=True))

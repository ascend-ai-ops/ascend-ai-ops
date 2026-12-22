"""Offline paired comparison, all durations in nanoseconds."""
from itertools import product
from statistics import median
from campaign import Pool,Trial,admit
from clock_review import END,PHASE,MS,DEADLINE,p95

CELLS=list(product(("decoder","joint"),("torch","ort")))
ORDER=[CELLS[i] for group in ((0,1,2,3),(1,3,0,2),(3,2,1,0),(2,0,3,1)) for i in group]


def admission():
    return {key:admit([Pool(i*300,"lab","cpu","local","matrix","harness",4,2,
                       50 if key=="changing" and i%2 else 100,3000) for i in range(7)],1800,Trial())
            for key in ("stable","changing")}


def arrivals():
    return [i*PHASE+j for i,stride in enumerate((20,4,20)) for j in range(0,PHASE,stride*MS)]


def review(data,sha):
    if (data["commit"]!=sha or data["auto_promote"] is not False or data["admission"]!=admission()
            or data["quota"]!="10000 10000" or not data["cpus"]
            or data["torch"]!="2.7.1+cpu" or data["ort"]!="1.22.1"):
        raise ValueError("environment")
    rows=[[a,b+4,c+8,16] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    runs=data["runs"]
    if (data["rows"]!=rows or [(r["model"],r["engine"]) for r in runs]!=ORDER
            or len({r["initial"] for r in runs})!=1
            or len({r["checkpoint"] for r in runs})!=2):
        raise ValueError("assignment")
    timeline=arrivals()
    arms={cell:[] for cell in CELLS}
    for r in runs:
        records=r["records"]
        tr=r["training"]
        updates=tr["updates"]
        if (not updates or tr["version"]!=len(updates)+1 or tr["trainer_end"]==r["initial"]
                or len(records)!=len(timeline) or not updates[0][0]<PHASE or updates[-1][1]<END):
            raise ValueError("missing work")
        ev=tr["final_eval"]
        if (ev["digest"]!=tr["trainer_end"] or ev["version"]!=tr["version"]
                or not 0<=ev["exact_matches"]<=32 or not 0<=ev["expected_reward"]<=1
                or tr["trainer_cpu_ns"]<=0 or tr["reads"]):
            raise ValueError("training provenance")
        previous=0
        for a,b in updates:
            if not previous<=a<b or a>=END:
                raise ValueError("training clock")
            previous=b
        steps=sum(b<=END for _,b in updates)
        previous=0
        peak=[]
        good=0
        for i,(due,begin,end,actions) in enumerate(records):
            if due!=timeline[i] or not max(previous,due)<=begin<end:
                raise ValueError("arrival")
            previous=end
            chunk=rows[16*(i%2):16*(i%2+1)]
            if actions!=[[a,b-4] for a,b,_,_ in chunk]:
                raise ValueError("command quality")
            if PHASE<=due<2*PHASE:
                peak.append(end-due)
            good+=16*int(end-due<=DEADLINE and end<=END)
        arms[r["model"],r["engine"]].append([p95(peak),steps,good])
    result={}
    for model in ("decoder","joint"):
        if len({r["checkpoint"] for r in runs if r["model"]==model})!=1:
            raise ValueError("unpaired weights")
        base,alt=arms[model,"torch"],arms[model,"ort"]
        passed=sum(b[0]<=DEADLINE and b[0]*10<=a[0]*9 and b[1]*10>=a[1]*9 and b[2]>=a[2]
                   for a,b in zip(base,alt))
        result[model]=dict(torch=list(map(median,zip(*base))),ort=list(map(median,zip(*alt))),
                           passed=passed,decision="repeat" if passed>=3 else "retain")
    return dict(results=result,auto_promote=False)

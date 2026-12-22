"""Audit every window, including isolated stalls hidden by a median."""
from clock_review import END,PHASE,DEADLINE,p95
from matrix_review import review


def inspect(data,sha):
    summary=review(data,sha)
    pairs={}
    for r in data["runs"]:
        records=r["records"]
        trained=r["training"]
        updates=trained["updates"]
        if (not all(type(x) is int for rec in records for x in rec[:3])
                or not all(type(t) is int for step in updates for t in step)
                or not any(a<finish and begin<b for due,begin,finish,_ in records
                           if PHASE<=due<PHASE*2 for a,b in updates)
                or any(type(k) is not int for *_,out in records for cmd in out for k in cmd)):
            raise ValueError("timing or output")
        ok=sum(16 for due,_,end,_ in records if end-due<=DEADLINE and end<=END)
        peak=[end-due for due,_,end,_ in records if PHASE<=due<PHASE*2]
        worst=max(records,key=lambda row:row[2]-row[0])
        pairs.setdefault((r["model"],r["engine"]),[]).append(dict(
            due=worst[0],wait=worst[1]-worst[0],execution=worst[2]-worst[1],
            timely=ok,p95=p95(peak),steps=sum(b<=END for _,b in updates),
            matches=trained["final_eval"]["exact_matches"]))
    for model,item in summary["results"].items():
        baseline=pairs[model,"torch"]
        candidate=pairs[model,"ort"]
        reasons=[]
        for i,(a,b) in enumerate(zip(baseline,candidate),1):
            flags=[]
            if b["p95"]>DEADLINE or b["timely"]<a["timely"]:
                flags.append("service")
            if b["steps"]*10<a["steps"]*9 or min(a["matches"],b["matches"])<32:
                flags.append("learning")
            if flags:
                reasons.append(dict(pair=i,flags=flags,base=a,candidate=b))
        item["veto"]=reasons
        item["guarded"]="retain" if reasons else item["decision"]
    return summary

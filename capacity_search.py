"""Propose policies based on prefix counts, reserving a fresh trial for validation."""
from itertools import product
from capacity_plan import ARMS,MS,SPAN,LOOK,design,sha


def classify(offsets,boundary):
    # At least 60 offers in the preceding 200ms is the synthetic busy threshold.
    return int(sum(boundary-LOOK<=t<boundary for t in offsets)>=60)


def features(data):
    rows = []
    for site in ("a","b"):
        for case,results in zip(design(data[site]["seed"],site),data[site]["cases"]):
            costs = {}
            for row in results["series"]:
                latencies = [x[3]-row["start"]-t for x,t in zip(row["calls"],case["due"])]
                screen = row["screen"] or row["service"].get("late")
                productive = row["service"].get("commits",[])
                recovery = productive[0][1]-row["start"]-case["cut"] if productive else 0
                held = max(0,row["marks"]["cut"]-screen[1]) if row["mode"]=="reserve" else 0
                costs[row["arm"]] = dict(
                    misses=sum(t>25*MS for t in latencies),offered=len(latencies),
                    urgent=sum(t>100*MS for t in latencies[::16]),late=int(recovery>150*MS),
                    preparation=held+(screen[2] if screen else 0))
            rows.append((site,case["due"],costs))
    return rows


def loss(x,goal):
    # Synthetic prices per window, with priority regressions checked separately.
    service = 1_000_000*x["misses"]//x["offered"]+100_000*x["late"]
    if goal=="cost":
        return service+500_000*x["preparation"]//SPAN
    if goal!="service":
        raise ValueError("unrecognized objective")
    return service


def propose(rows,boundary,goal):
    board = []
    for pair in product(ARMS,repeat=2):
        chosen = [scores[pair[classify(offsets,boundary)]] for _,offsets,scores in rows]
        board.append(dict(plan=list(pair),urgent=sum(x["urgent"] for x in chosen),
                          loss=sum(loss(x,goal) for x in chosen)))
    selected = min(board,key=lambda r:(r["urgent"],r["loss"]))
    return dict(boundary=boundary,selected=selected,board=sha(board),budget=len(board))


DEVELOPMENT = ("51420613486","057e8e2aa609097636bb9383f2064505e325748b",
               "539eabdcb7f5b634896c8afa5ecad8f82b4aeb229ea70d7e3365290ab8e5ecf3")
GOALS = ("service","cost")
METHODS = {"early":200*MS,"recent":650*MS}


def freeze():
    from capacity_archive import replay
    source = replay(*DEVELOPMENT)
    rows = features(source)
    rules = {goal+"-"+m:propose(rows,b,goal) for goal in GOALS for m,b in METHODS.items()}
    return dict(source=list(DEVELOPMENT),rules=rules,arms=["demand",*rules],
                base_seeds=[source[s]["seed"] for s in ("a","b")],
                window_ms=200,busy_count=60,release=False)


def verify_seal():
    import json
    from pathlib import Path
    plan = json.loads(Path(__file__).with_name("capacity-seal.json").read_bytes())
    if plan!=freeze():
        raise ValueError("proposal source or rules changed")
    return plan


if __name__=="__main__":
    import json
    from pathlib import Path
    Path("capacity-seal.json").write_text(json.dumps(freeze(),sort_keys=True,indent=2)+"\n")


def adjudicate(groups):
    """A challenger must avoid regressions on every host and traffic regime."""
    def against(proposed,control,goal):
        regressions = []
        scores = {}
        for site in ("a","b"):
            total = [0,0]
            for key,arms in groups.items():
                if not key.startswith(site+"/"):
                    continue
                new,old = arms[proposed],arms[control]
                for k in ("miss","urgent_miss","late"):
                    if new[k]>old[k]:
                        regressions.append([key,k])
                for i,row in enumerate((new,old)):
                    total[i] += row[goal+"_loss"]
            scores[site] = total
        outcome = "reject" if regressions or any(x>y for x,y in scores.values()) else (
            "retest" if all(x<y for x,y in scores.values()) else "keep")
        return dict(proposed=proposed,control=control,objective=goal,per_site=scores,
                    regressions=regressions,decision=outcome,rollback=control)
    local = {g+"-"+m:against(g+"-"+m,"demand",g) for g in GOALS for m in METHODS}
    methods = {g:against(g+"-recent",g+"-early",g) for g in GOALS}
    goals = {m:against("cost-"+m,"service-"+m,"cost") for m in METHODS}
    for m in METHODS:
        old = against("cost-"+m,"service-"+m,"service")
        goals[m]["service_check"] = old["per_site"]
        if old["decision"]=="reject":
            goals[m]["decision"] = "reject"
    return dict(local=local,methods=methods,objectives=goals,release=False)

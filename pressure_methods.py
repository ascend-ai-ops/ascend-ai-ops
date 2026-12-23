"""One global routing choice. Freeze it before opening the second run's receipts."""
from delivery_pressure import ARMS,SITES
from slot_review import need

TRAIN = "51382300507"
EVALUATION = "f595b03574293b743b7c1a6dfb385cc423eb2a1f"
TARGETS = ("delivery","delivery_with_diversions")
METHODS = ("raw","exposure")
METRICS = ("priority_missed","train_late","ordinary_missed")


def safety(report,policy,base):
    failures = []
    for key,c in report["groups"].items():
        if not key.endswith("/"+policy):
            continue
        ref = report["groups"][key.rsplit("/",1)[0]+"/"+base]
        if c["priority_missed"] or c["train_late"] or c.get("posting_crossed",0) or c.get("posted_priority_late",0):
            failures.append(key+"/floor")
        for metric in METRICS:
            if c[metric]>ref[metric]:
                failures.append(key+"/"+metric)
    return failures


def score(report,policy,target,method):
    need(method in METHODS and target in TARGETS and policy in ARMS,"unknown choice")
    value = 0
    diverted = 0
    for site in SITES:
        table = report["reviews"][site]["results"]
        arm = table[policy]
        baseline = table["shared"]
        need(arm["windows"]==12 and arm["offered"]==768,"trial budget")
        gain = arm["timely"]-baseline["timely"]
        # Never credit an improvement where the controller did not act.
        # Losses remain visible regardless of activation.
        if method=="exposure" and (not arm["diverted"] or not baseline["writer_busy16"]):
            gain = min(0,gain)
        value += 4*gain
        diverted += arm["diverted"]
    if target=="delivery_with_diversions":
        value -= diverted
    return value


def propose(report):
    proposals = {}
    for target in TARGETS:
        for method in METHODS:
            scores = {p:score(report,p,target,method) for p in ARMS}
            eligible = [p for p in ARMS if p!="shared" and scores[p]>0 and not safety(report,p,"shared")]
            def rank(p):
                actions = sum(report["reviews"][site]["results"][p]["diverted"] for site in SITES)
                return scores[p],-actions if method=="exposure" else 0
            selected = max(eligible,key=rank,default="shared")
            proposals[target+"/"+method] = dict(scores=scores,selected=selected,windows=144)
    return proposals


def evaluate(proposals,holdout):
    outcomes = {}
    for key,proposal in proposals.items():
        target,method = key.split("/")
        policy = proposal["selected"]
        reasons = safety(holdout,policy,"shared")
        gain = score(holdout,policy,target,"raw")
        if gain<=0:
            reasons.append("no strict gain")
        outcomes[key] = dict(policy=policy,gain=gain,reasons=reasons,release=False)
    for target in TARGETS:
        raw = outcomes[target+"/raw"]
        new = outcomes[target+"/exposure"]
        new["method_review"] = (not new["reasons"] and new["gain"]>raw["gain"]
                                and not safety(holdout,new["policy"],raw["policy"]))
    return outcomes

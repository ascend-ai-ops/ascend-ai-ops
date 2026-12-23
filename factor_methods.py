"""Separate execution choices from the proposal method and the occupancy objective."""
from itertools import product

from factor_protocol import ARMS,MODES,SHAPES,flags
from slot_protocol import SLO,SPAN,sha
from slot_review import need

CHOICES = tuple(product(ARMS,MODES))
RULES = tuple(product(CHOICES,repeat=2))
REFERENCE = (("reserve","raw"),)*2
GOALS = ("delivery","occupancy")
METHODS = ("mean","worst_regret","observed")


def score(data,rule,goal):
    """An input profile is known before a window. The return regime is hidden."""
    need(goal in GOALS and len(rule)==2,"profile selection")
    rows = []
    for sample in ("a","b"):
        for profile,choice in zip(SHAPES,rule):
            arm,mode = choice
            cells = data["arms"][arm]["groups"][sample][profile]
            current = cells[mode]
            need(current["offered"]>0,"empty workload")
            cost = current["miss"]*1_000_000//current["offered"]
            if goal=="occupancy":
                cost += current["occupied"]*10_000//(4*SPAN)
            rows.append(dict(site=sample,shape=profile,loss=cost,
                             ordinary=current["ordinary"],miss=current["miss"],
                             priority=current["priority"],training=current["late"],
                             unfinished=4*SLO["updates"]-current["updates"],
                             merged=current["merged"],overtakes=current["overtakes"]))
    return rows


def reasons(rule,rows,base):
    result = []
    for new,old in zip(rows,base):
        prefix = new["site"]+"/"+new["shape"]+"/"
        for metric in ("priority","training","unfinished"):
            if new[metric]:
                result.append(prefix+metric)
        for metric in ("ordinary","miss"):
            if new[metric]>old[metric]:
                result.append(prefix+metric)
    for option,metric in (("prioritize","overtakes"),("merge","merged")):
        profiles = [p for p,(_,mode) in zip(SHAPES,rule) if flags(mode)[option]]
        if profiles:
            for site in ("a","b"):
                if not any(r[metric] for r in rows if r["site"]==site and r["shape"] in profiles):
                    result.append(site+"/unobserved/"+metric)
    return result


def unobserved(rule,rows):
    failures = []
    for profile,(_,mode) in zip(SHAPES,rule):
        for flag,key in (("prioritize","overtakes"),("merge","merged")):
            for item in rows:
                if item["shape"]==profile and flags(mode)[flag] and not item[key]:
                    failures.append(item["site"]+"/"+profile+"/unobserved/"+key)
    return failures


def search(data,goal,method):
    need(method in METHODS,"method")
    baseline = score(data,REFERENCE,goal)
    board = []
    for rule in RULES:
        rows = score(data,rule,goal)
        change = [r["loss"]-b["loss"] for r,b in zip(rows,baseline)]
        veto = reasons(rule,rows,baseline)
        if method=="observed":
            veto = sorted(set(veto+unobserved(rule,rows)))
        board.append(dict(veto=veto,mean4=sum(change),worst=max(change),
                          edits=sum(x!=y for x,y in zip(rule,REFERENCE))))
    def rank(index):
        r = board[index]
        a,b = r["mean4"],r["worst"]
        if method in ("worst_regret","observed"):
            a,b = b,a
        return len(r["veto"]),a,b,r["edits"],index
    i = min(range(len(board)),key=rank)
    return dict(rule=[list(c) for c in RULES[i]],rank=board[i],explored=len(board),board=sha(board))


def propose(data,source,trial):
    need(source["run"]!=trial["run"],"cannot train on holdout")
    return dict(source=source,trial=sha(trial),reference=[list(c) for c in REFERENCE],
                profiles=list(SHAPES),require_trigger_per_profile=True,penalty_ppm=10000,release=False,
                selections={g:{m:search(data,g,m) for m in METHODS} for g in GOALS})


def comparison(data,left,right,goal):
    new,old = [score(data,rule,goal) for rule in (left,right)]
    veto = reasons(left,new,old)+unobserved(left,new)
    # Every comparison also retains the customer's original guardrails.
    original = score(data,REFERENCE,goal)
    veto.extend("original/"+x for x in reasons(left,new,original) if x not in veto)
    change = [r["loss"]-b["loss"] for r,b in zip(new,old)]
    if max(change)>0 or sum(change)>=0:
        veto.append("no strict gain without regression")
    status = "same" if left==right else ("reject" if veto else "review")
    return dict(status=status,rollback=right,change_ppm=change,reasons=veto)


def review(data,plan):
    """Release remains disabled. Each layer has a separate control and veto."""
    rules = plan["selections"]
    executions,methods,targets = {},{},{}
    for g in GOALS:
        executions[g] = {}
        for m in METHODS:
            rule = rules[g][m]["rule"]
            executions[g][m] = comparison(data,rule,plan["reference"],g)
        methods[g] = {}
        for prev,method in zip(METHODS,METHODS[1:]):
            old,new = [rules[g][m]["rule"] for m in (prev,method)]
            methods[g][method] = dict(change=comparison(data,new,old,g),restore=prev)
    for m in METHODS:
        old,new = [rules[g][m]["rule"] for g in GOALS]
        targets[m] = dict(change=comparison(data,new,old,"occupancy"),restore="delivery")
    return dict(executions=executions,methods=methods,objectives=targets,release=False)

"""Independent reconstruction from the six scheduled payloads and both closed inventories."""
import json
from pathlib import Path
import re
import sys

from recipient_case import case
from slot_protocol import sha
from slot_review import need


def sealed_inventory(store, scope, batch, numbers):
    """Rebuild every row from the independently scoped requests, in their original key order."""
    need(len(batch) == len(numbers), "incomplete recipient inventory")
    rows = [[o[2], sha(o), ticket] for o, ticket in zip(batch, numbers)]
    return dict(store=store, scope=scope, rows=rows, seal=sha([store, scope, rows]))


def probe_answer(store, order, ticket, seal):
    return dict(store=store, order=order, ticket=ticket,
                status="present" if ticket else "absent" if seal else "unknown", seal=seal)


def audit(trace,commit,run):
    proposal = case(commit,run)
    need(all(sha(trace[k])==sha(v) for k,v in proposal.items()),"changed source")
    orders = proposal["orders"]
    a,b = trace["primary"],trace["successor"]
    need(a!=b and all(re.fullmatch("[0-9a-f]{32}",v) for v in (a,b)),"receiver identity")
    need(trace["kind"]==dict(accepted=4,absent=2,unresolved_before_close=2,
         refused_after_replacement=6,release=False) and trace["crash"]==73,"missing interruption")
    ids = [1,2,None,3,None,4]
    keys = [o[2] for o in orders]
    replacement = [*orders[2][:3],2,*orders[2][4:]]

    def manifest(store,batch,numbers):
        return sealed_inventory(store, ["blue","desk",batch[0][3]], batch, numbers)

    first = manifest(a,orders,ids)
    second = manifest(b,[replacement],[1])
    need(sha([trace["first"],trace["second"]])==sha(trace["sealed_again"])==sha([first,second]),
         "changed or incomplete recipient evidence")

    def answers(store,items,numbers,seal):
        return [probe_answer(store, order, number, seal) for order,number in zip(items,numbers)]

    def state(stage):
        observed = stage!="open"
        closed = stage not in ("open","blind")
        reviewed = stage in ("review","final")
        phases = []
        units = []
        for i,(key,ticket) in enumerate(zip(keys,ids)):
            status = "unknown"
            if closed:
                status = "posted" if ticket else "absent"
                if ticket:
                    units.append([key,1,a,ticket])
            if reviewed and not ticket:
                status = "approved" if i==2 else "cancelled"
            phases.append([key,1,status,ticket if observed else None])
        grants = [[run,1,a,first["seal"] if observed else None]]
        if stage=="final":
            phases.append([keys[2],2,"posted",1])
            units.append([keys[2],2,b,1])
            grants.append([run,2,b,second["seal"]])
        reviews = [[keys[2],"case-2","retry"],[keys[4],"case-4","cancel"]] if reviewed else []
        return dict(phases=phases,reviews=reviews,units=sorted(units),grants=grants)

    def check(name,bodies,results,stage):
        expected = dict(probes=bodies,results=results,reclaims=[None]*len(bodies),state=state(stage))
        need(sha(trace[name])==sha(expected),"incorrect reconciliation "+name)

    check("open",answers(a,orders,ids,None),["hold"]*6,"open")
    check("blind",[dict(status="no_reply")]*6,["hold"]*6,"blind")
    seen = answers(a,orders,ids,first["seal"])
    check("known",seen,["posted" if t else "absent" for t in ids],"known")
    check("repeat",seen,["duplicate"]*6,"known")
    need(sha(trace["review"])==sha(dict(votes=["denied","denied","denied","approved","denied","cancelled"],
         state=state("review"))),"invalid manual authority")
    need(trace["stale"]==[{"status":"closed"}]*6 and trace["retry"]==[{"status":"no_reply"}],"unexpected resend")
    after = answers(b,[replacement],[1],second["seal"])
    check("recovered",after,["posted"],"final")
    check("duplicate",after,["duplicate"],"final")
    need(sha(trace["late"])==sha(dict(outcome="duplicate",state=state("final"))),"late evidence changed accounting")
    if commit!="91af455db4f211c1918471d6802d168e30f0b05f":
        challenged = state("final")
        challenged["phases"][1][2] = "dispute"
        need(sha(trace["conflict"])==sha(dict(probe=dict(seen[1],ticket=102),
             attempts=["dispute","dispute",None],state=challenged)),"lost dispute or double charge")
    baseline = {"91af455db4f211c1918471d6802d168e30f0b05f","8420e1461b6414518027528019d397edf5b4922f"}
    if commit not in baseline:
        owners = trace["owners"]
        stale,fresh = trace["old_copy"],trace["fresh_copy"]
        instances = [r[0] for r in owners]+[stale["origin"],fresh["origin"]]
        need(len(owners)==2 and all(len(pair)==2 and pair[0]==pair[1] for pair in owners) and
             len(set(instances))==4 and all(re.fullmatch("[a-f0-9]{64}",v) for v in instances),
             "replacement is not independent")
        invalid = manifest(a,orders,[None]*6)
        need(sha(stale["manifest"])==sha(invalid) and sha(fresh["manifest"])==sha(first),
             "wrong snapshot")
        refused = dict(blocked=True,state=state("open"),probes=answers(a,orders,[None]*6,invalid["seal"]))
        need(sha(stale["result"])==sha(refused),"old snapshot accepted as authoritative")
    return dict(requests=6,first_accepted=4,proved_absent=2,blind_held=6,
                approved_retries=1,cancelled=1,posted=5,duplicate_units=0,release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("recipient-flow.json").read_bytes()),*sys.argv[1:]),sort_keys=True))

"""Shadow reward comparison. This module cannot change the service contract or grant."""
from collections import Counter
from slot_protocol import MS
from slot_review import need

OBJECTIVES = ("service","confirmed")
METHODS = ("fenced","reserve")


def score(cases,source,report):
    """Compare equal requests and updates under the same primary and alternative deadlines."""
    result = {}
    need(len(cases)==len(source["records"])==144,"missing method budget")
    for case,row in zip(cases,source["records"]):
        mode = case["mode"]
        counts = result.setdefault(mode,Counter())
        counts.update(windows=1,updates=len(row["training"]["steps"]))
        for event in row["events"]:
            i = event["index"]
            deadline = row["begin"]+case["arrivals"][i]+(100 if i in case["priority"] else 25)*MS
            served = event["state"]=="accept" and event["finished"]<=deadline
            confirmed = served and event["accounted"]<=deadline
            valid = confirmed and (event["limit"] is None or event["accounted"]<event["limit"])
            counts.update(requests=1,service=int(served),confirmed=int(valid),
                          late_receipt=int(served and not confirmed),late_grant=int(confirmed and not valid))
    for name,r in result.items():
        arm = report["modes"][name]
        need((r["windows"],r["requests"],r["updates"])==(36,2304,432),"unequal exposure")
        need(r["requests"]-r["service"]==arm["priority_missed"]+arm["ordinary_missed"]
             and r["service"]==r["confirmed"]+r["late_receipt"]+r["late_grant"],"incorrect reward")
    return {mode:dict(counts=counts,reward={objective:2*counts[objective]-counts["requests"]
            for objective in OBJECTIVES}) for mode,counts in result.items()}


def decide(values,report):
    """New objective and method are separately reviewable. A gain never cancels a veto."""
    need(set(values)=={"serial","pruned",*METHODS},"unknown methods")
    ranking = {}
    for objective in OBJECTIVES:
        eligible = [m for m in METHODS if report["reviews"][m]["status"]=="review"
                    and values[m]["reward"][objective]>values["serial"]["reward"][objective]]
        ranking[objective] = max(eligible,key=lambda m:values[m]["reward"][objective],default="serial")
    # A target change reclassifies past customer obligations. Only the customer can authorize it.
    target = dict(current="service",proposed="confirmed",status="needs_customer_review",
                  reclassified={m:v["counts"]["service"]-v["counts"]["confirmed"] for m,v in values.items()},
                  restore="service",release=False)
    differences = {o:values["reserve"]["reward"][o]-values["fenced"]["reward"][o] for o in OBJECTIVES}
    reasons = []
    if report["reviews"]["reserve"]["status"]!="review":
        reasons.append("candidate veto")
    if min(differences.values())<=0:
        reasons.append("no consistent reward gain")
    if ranking["service"]!="reserve":
        reasons.append("not selected on current objective")
    method = dict(current="fenced",proposed="reserve",difference=differences,
                  status="reject" if reasons else "review",reasons=reasons,restore="fenced",release=False)
    return dict(target=target,method=method,selection=ranking,operating_baseline="serial",release=False)

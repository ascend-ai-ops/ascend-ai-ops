"""Reconcile one file meter against the controller's durable attempt identities."""
from lease_bill import match_epochs


def reconcile(run,steps,leases,attempts,receipts):
    # In this experiment one lease and hold are issued for each attempt.
    # The witness rows are a fresh catalog join, not meter-supplied identities.
    expected = {}
    live = []
    for index,(name,owner,compute,storage,step,digest,state) in enumerate(attempts):
        if (state not in ("live","aborted") or type(compute)!=int or type(storage)!=int
                or len(name)!=32 or type(step)!=int or step<=0):
            return "invalid"
        identity = (name,owner,compute,storage,step)
        event = f"attempt-{index}"
        expected[event] = identity,""
        if state=="live":
            live.append((step,owner,compute,digest))
        else:
            expected[f"reverse-{index}"] = identity,event
    if live != [tuple(s) for s in steps] or len({a[0] for a in attempts})!=len(attempts):
        return "conflict"
    seen = set()
    for r in receipts:
        line = r["line"]
        event = line["event"]
        actual = (r["name"],line["owner"],r["epoch"],r["storage"],line["step"])
        if type(r["storage"])!=int or expected.get(event)!=(actual,line["reverses"]):
            return "conflict"
        seen.add(event)
    matched = match_epochs(steps,leases,run,receipts)
    if matched=="matched" and seen!=set(expected):
        return "pending"
    return matched

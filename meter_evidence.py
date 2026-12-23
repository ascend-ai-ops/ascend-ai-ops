"""Verify raw orders, then apply synthetic customer policies without changing measured times."""
from hashlib import sha256
import json
from pathlib import Path
from alarm_review import require
from meter_review import compare,SEQUENCES,SLICES

# Each tuple identifies the immutable Actions upload and its per-order payloads.
TRIALS = {
    "separate": ("51431592346","84c33fad38b7ab71d8def8149767dc85ba52eebd",{
        "A-shared":"9ce18ee1f6d4a67b0ecaa093c5ac3de08dba2912f72383e5a34ab40f38898854",
        "A-separate":"d6542b8b62b3bd902d029328dfb9dee81546aa4e25fc77f08a5514c1599777e0",
        "B-shared":"073968c4f87203cb4fec5b3c38443431510ccad7a226ccdff9dbb8667757dba5",
        "B-separate":"08755a2edeb4e2590f36c11dbcf16c22dd0f4ba1b43af10d4af4aa6011187d28"}),
    "sliced": ("51433068664","b37ed252cc0c4bcb0fa64fcddcccc05b3f0d7c89",{
        "A-shared":"1a8d2f37e063cc8f4ea670bc92b4e6d72547a4089848c348d6500df963326d7d",
        "A-sliced":"aaf39320ef836672a71724dfbc67b4bc5600b37da5d97bd3d2e9edf75e48c7af",
        "B-shared":"f8da15e741d24f75de40c86ba89d44f1d0e5c361abc9b8fdf533888c9747d8d2",
        "B-sliced":"228dc3c220ea153c48ea31ef6b0e417d6b81e2ce58f34344cf7cb347fc7801c1"}),
}


def load(candidate):
    number,sha,digests = TRIALS[candidate]
    sequence = SLICES if candidate=="sliced" else SEQUENCES
    orders = {}
    for group,layouts in sequence.items():
        orders[group] = {}
        for layout in layouts:
            key = group+"-"+layout
            path = Path(__file__).with_name("examples")/("meter-"+number+"-"+key+".json")
            raw = path.read_bytes()
            require(sha256(raw).hexdigest()==digests[key],"altered raw order")
            orders[group][layout] = json.loads(raw)
    return orders,sha,number+"-1"


def assess(report,candidate,*,extra_file,limit_ms):
    """Post-hoc policy sensitivity. The real order's contract and release state are unchanged."""
    require(type(extra_file) is bool and type(limit_ms) is int and limit_ms>0 and
            candidate in TRIALS and report["release"] is False,"invalid policy")
    reasons = []
    if candidate=="separate" and not extra_file:
        reasons.append("file_not_authorized")
    if report["paired_gate"] is not True:
        reasons.append("failed_pair")
    for group,pair in report["results"].items():
        row = pair[candidate]
        if row["meter_ns"]>limit_ms*1_000_000:
            reasons.append(group+"_usage_late")
    return dict(review=not reasons,veto=reasons,release=False)


def study():
    reports = {}
    for candidate in TRIALS:
        trial = compare(*load(candidate),sliced=candidate=="sliced")
        policies = [dict(extra_file=allow,limit_ms=limit,
                         **assess(trial,candidate,extra_file=allow,limit_ms=limit))
                    for allow in (False,True) for limit in (350,500)]
        reports[candidate] = dict(**trial,policies=policies)
    return reports


if __name__=="__main__":
    print(json.dumps(study(),sort_keys=True,indent=2))

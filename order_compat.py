"""No Ray or PyTorch required to compare two independent CPU calibrations."""
import json
from pathlib import Path
import re
import sys
from alarm_review import require,same


def valid(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value)


def validate(machine):
    require(valid(machine["boot"]) and machine["cpu"] and machine["threads"]==1
            and machine["torch"]=="2.7.1+cpu" and machine["dispatch"],"runtime identity")
    require(set(machine["source"])=={"cpu_sequence.py","cpu_harness.py","lease_worker.py","recovery_profile.py"}
            and all(valid(v) for v in machine["source"].values()),"runtime source")
    rows = machine["baseline"]
    require(len(rows)==4,"incomplete host trial")
    for n,row in enumerate(rows,2):
        ref = row["reference"]
        require(ref["version"]==n and valid(ref["digest"]) and 0<=ref["exact_matches"]<=32 and
                0<=ref["expected_reward"]<=1 and valid(row["rng"]) and valid(row["adam"]),"invalid state")
    return rows


def source(data):
    log = data["state_audit"]
    expected = validate(log["machine"])
    require(len(log["committed"])==len(data["steps"])==4,"missing commit")
    for n,(receipt,commit,reference) in enumerate(zip(data["steps"],log["committed"],expected),1):
        require(receipt[0]==n and same(commit,dict(step=n,digest=receipt[3],state=reference)),
                "local state diverged at step "+str(n))
    require(same(expected[-1]["reference"],data["restored"]) and
            same(data["restored"],data["reference"]),"mismatched final evaluation")
    return log["machine"]


def compare(data,candidate):
    original = source(data)
    actual = validate(candidate)
    require(candidate["revision"]==data["commit"] and candidate["run"]==data["order"]["run"],
            "different order or revision")
    require(original["boot"]!=candidate["boot"] and original["source"]==candidate["source"],
            "same boot or different program")
    diff = {}
    for i,(a,b) in enumerate(zip(original["baseline"],actual),1):
        for key in ("adam","rng","reference"):
            if not same(a[key],b[key]):
                diff.setdefault(key,[]).append(i)
    return dict(source_cpu=original["cpu"],candidate_cpu=candidate["cpu"],
                local_steps=4,differences=diff,calibration="hold" if diff else "match",
                transferred=False,release=False)


if __name__=="__main__":
    print(json.dumps(compare(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:])),sort_keys=True))

"""No Ray or PyTorch required to compare two independent CPU calibrations."""
import json
from pathlib import Path
import re
import sys
from alarm_review import require,same


# Retain the original source set for frozen orders. Only the controller worker changed.
PINNED = {
    "cpu_sequence.py": "d5d9c45029ced9c09085490987f017ad3db6b3e0e6fb8abf5104f9b9b95aa5f1",
    "cpu_harness.py": "33c6f1d368af010b18fb9cb0f2d2027abb59f7608e0d69122fedd40abd71eb2e",
    "lease_worker.py": "452194e3803f9fe1d5824b598cbf96b15e75138273e41a93cba2170a27095e23",
    "recovery_profile.py": "10d561a589442b0691f8c8f3ddc64b62d8144deaa0f3b044e95d4bcecae371ee",
}
FEEDBACK_SOURCES = {**PINNED, "lease_worker.py": "ea853c286b266709b469ac2a45ef4efe29a3f31f4517aa265664fe84c41ace37"}
TRAJECTORY_SOURCES = {**PINNED, "lease_worker.py": "aa3976556fec1a8185a287c0851c9e831efb9dbcc3bd062ea29a81b38bbab1e7"}


def valid(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value)


def validate(machine):
    require(valid(machine["boot"]) and machine["cpu"] and machine["threads"]==1
            and machine["torch"]=="2.7.1+cpu" and machine["dispatch"],"runtime identity")
    require(machine["source"] in (PINNED, FEEDBACK_SOURCES, TRAJECTORY_SOURCES),"runtime source")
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

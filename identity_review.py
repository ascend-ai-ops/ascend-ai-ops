"""Rebuild expected observations from file operation semantics, independently of the search."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from restart_review import require, same


def audit(report,commit,run):
    require(report["commit"]==commit and report["run"]==run and report["release"] is False
            and same(report["origin_pairs"],5),"wrong identity")
    observed = set()
    before = ["none","replace_equal","replace_bad","unlink","in_place","truncate"]
    after = ["none","replace_bad","replace_equal","truncate","unlink"]
    for group,ops,timing in [("development",before,"before"),("challenges",after,"after")]:
        require([r["action"] for r in report[group]]==ops,"missing operation")
        for event in report[group]:
            key = event["seed"]
            require(re.fullmatch("[a-f0-9]{64}",key) and key not in observed,"repeated payload")
            observed.add(key)
            original = bytes.fromhex(key)*128
            bad = bytes([original[0]^1])+original[1:]
            op = event["action"]
            def identity(data,old=True,count=1):
                return dict(original=old,links=count,digest=sha256(data).hexdigest(),size=len(data))
            start = identity(original)
            if op in ("truncate","in_place","none"):
                final = held = identity({"truncate":original[:-1],"in_place":bad,"none":original}[op])
            else:
                held = identity(original,count=0)
                final = None if op=="unlink" else identity(bad if op=="replace_bad" else original,False)
            require(same(event,dict(seed=key,expected=start["digest"],action=op,timing=timing,
                    probe=final if timing=="before" else start,held=held if timing=="before" else start,
                    final_held=held,consumer=final)),"file contract")
    def errors(count):
        return dict(false_accept=count,false_reject=0)
    def proposal(field,count):
        return dict(candidate=["held_ok",field],conflicts=count*(4-count),baseline=errors(count),
                    vary=["visible","same_size","current_digest","original_inode"],
                    train=errors(0),shifted=errors(count+1))
    expected = dict(bytes=proposal("current_digest",2),object=proposal("original_inode",3))
    require(same(report["proposals"],expected),"changed method or judgement")
    return dict(shifted={k:v["shifted"] for k,v in expected.items()},decisions="reject",release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("file-identity.json").read_bytes()),*sys.argv[1:])))

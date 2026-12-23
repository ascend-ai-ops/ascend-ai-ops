"""Check fault boundaries, independent receiver readback and two invoice passes."""
import json
from pathlib import Path
import re
import sys

from restart_review import require, same
from site_review import ARCHIVE

EXPECTED = [
    ["normal",0,0,[200,44582]],
    ["after_commit",-9,0,[0,0]],
    ["mid_body",-9,0,[0,4096]],
    ["client_saved",0,-9,None],
]


def audit(report,commit,run):
    require(report["schema"]=="delivery-v1" and report["run"]==run and report["commit"]==commit
            and report["release"] is False and len(report["orders"])==len(report["requests"])==4,
            "source")
    ids = report["grants"]
    require(set(ids)=={"1","2","3","4"} and len(set(ids.values()))==4
            and all(re.fullmatch("[a-f0-9]{32}",v) for v in ids.values()),"delivery tags")
    endpoint = report["endpoint"]
    require(len(endpoint["grants"])==4 and len(endpoint["trace"])==16,"endpoint count")
    previous = 0
    posted = []
    for i,(fault,server,client,reply) in enumerate(EXPECTED):
        seq = i+1
        tracking = ids[str(seq)]
        require(same(report["requests"][i],[
                dict(fault=fault,server=server,client=client,reply=reply),
                dict(fault="duplicate",server=0,client=0,reply=[409,0])]),"fault or retry")
        expires = endpoint["grants"][i][2]
        require(same(endpoint["grants"][i],[seq,ARCHIVE,expires,"used"]),"consumption")
        for j,action in enumerate(["reserve","arm","served","duplicate"]):
            row = endpoint["trace"][4*i+j]
            require(same(row[:2],[seq,action]) and type(row[2])==int and previous<row[2]<expires,
                    "endpoint receipt")
            previous = row[2]
        stored = None
        if seq in (1,4):
            stored = dict(tracking=tracking,size=44582,object=ARCHIVE)
            posted.append([seq,tracking,ARCHIVE])
        require(same(report["orders"][i],dict(seq=seq,tracking=tracking,expected=ARCHIVE,
                     size=44582,stored=stored)),"receiver bytes")
    require(same(report["rounds"],[dict(actions=[[1,state],[2,"hold"],[3,"hold"],[4,state]],
            posted=posted) for state in ("posted","unchanged")]),"unexpected settlement")
    return dict(consumed=4,complete=2,held=2,duplicate_denials=4,new_on_replay=0,release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("delivery.json").read_bytes()),*sys.argv[1:])))

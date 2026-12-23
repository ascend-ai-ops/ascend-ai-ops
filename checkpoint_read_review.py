"""Link independent file recovery, endpoint consumption and training-meter receipts."""
import json
from pathlib import Path
import re
import sys

from fork_review import audit as training
from restart_review import require, same


def audit(data,commit,run):
    result = training(data,commit,run)
    transfer = data["transfer"]
    client = transfer["client"]
    nodes = transfer["servers"]
    orders = transfer["orders"]
    require(client["binds"]==[] and len(nodes)==len(orders)==3,"receiver isolation")
    containers = {node["container"] for node in nodes+[client]}
    require(len(containers)==4 and all(re.fullmatch("[0-9a-f]{64}",x) for x in containers),
            "container identities")
    ids = set()
    previous = 0
    for i,(node,order,proof) in enumerate(zip(nodes,orders,data["proofs"]),1):
        tracking = node["tracking"]
        require(re.fullmatch("[0-9a-f]{32}",tracking) and tracking not in ids,"delivery tracking")
        ids.add(tracking)
        obj,size = proof["file"],proof["size"]
        require(same(node["seq"],i) and node["binds"]==[["/copy/receipt",False]]
                and 100000<size<=8388608,"file or mount")
        require(same(node["receipt"],dict(status=200,bytes=size,object=obj,duplicate=409))
                and same(order,dict(seq=i,tracking=tracking,expected=obj,size=size,
                         stored=dict(tracking=tracking,object=obj,size=size))),"receiver and restore")
        ledger = node["ledger"]
        deadline = ledger["grants"][0][2]
        require(same(ledger["grants"],[[i,obj,deadline,"used"]])
                and len(ledger["trace"])==4,"bound grant")
        for row,label in zip(ledger["trace"],["reserve","arm","served","duplicate"]):
            require(same(row[:2],[i,label]) and type(row[2])==int and previous<row[2]<deadline,
                    "event history")
            previous = row[2]
    return dict(**result,received_files=3,duplicate_reads_denied=3,
                received_bytes=sum(order["size"] for order in orders))


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("checkpoint.json").read_bytes()),*sys.argv[1:])))

"""Independent oracle reconstructing every journal record from checked sender evidence."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from restart_review import audit as restart, require, same


def anchor(rows):
    return [len(rows),sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()]


def audit(d,commit,run):
    result = restart(d,commit,run)
    f = d["fork"]
    a,b = f["writers"]
    require(len({a,b,f["book"]})==3 and all(re.fullmatch("[0-9a-f]{32}",x)
            for x in (a,b,f["book"])) and same(f["epochs"],[1,2]),"identities")
    messages = [m for m,_ in d["outbox"]]
    originals = {m["event"]:m for m in messages}
    rows = [[1,a,originals[key],status] for key,status in d["receiver"]["visits"]]
    seed,main = anchor(rows[:6]),anchor(rows)
    nodes = f["nodes"]
    require(set(nodes)=={"meter","spare","journal"} and len({n["id"] for n in nodes.values()})==3,
            "separate containers")
    for name,node in nodes.items():
        require(re.fullmatch("[0-9a-f]{64}",node["id"]) and node["volume"]==name+"-data"
                and same(node["start"],seed if name=="spare" else anchor([])),"mount or history")
    require(same(f["seed"],seed) and same(f["lost"],anchor(rows[:7])),"loss boundary")
    probe = dict(messages[0],run=run+"-probe")
    late = dict(probe,compute=probe["compute"]+87)
    require(same(f["inflight"],dict(point="preflight",message=late,head=main))
            and f["resume"]==dict(point="resumed"),"missing in-flight request")
    for name,count in (("early",2),("late",1),("stale",2),("offline",2)):
        require(same(f[name],[[503,{"ready":False}]]*count),name)
    require(same(f["held"],[main]*3) and same(f["caught"],[
            [200,d["receiver"]],[200,dict(head=main,ready=True)]]),"catch-up or partition")
    visits,replies = [],[]
    for msg,status,code in ((probe,"inserted",200),(probe,"duplicate",200),(late,"conflict",409)):
        rows.append([2,b,msg,status])
        visits.append([msg["event"],status])
        replies.append([code,dict(run=msg["run"],event=msg["event"],result=status)])
    replies.extend([[200,dict(events=[probe],visits=visits)],[200,d["receiver"]]])
    require(same(f["online"],replies) and same(f["records"],rows)
            and same(f["final"],[main,anchor(rows),anchor(rows)]),"fork or altered receipt")
    return dict(**result,replayed=len(rows)-3-seed[0],denied=7,probe_conflicts=1)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("fork.json").read_bytes()),*sys.argv[1:])))

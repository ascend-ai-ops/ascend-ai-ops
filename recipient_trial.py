"""Two private network namespaces. Only the synthetic controllers have the control volume."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from recipient_case import KIND,case,recipient
from slot_review import need
from slot_protocol import sha

IMAGE = "python:3.12-slim"


def docker(*args,payload=None,expected=0):
    result = subprocess.run(["docker",*args],input=json.dumps(payload) if payload is not None else "",
                            capture_output=True,text=True,timeout=90)
    if result.returncode!=expected:
        raise RuntimeError("unexpected exit "+str(result.returncode)+" "+result.stderr[-1200:])
    return result.stdout.strip()


def trial(commit,run,folder):
    need(subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()==KIND[1],
         "incorrect service revision")
    sys.path.insert(0,str(folder))
    from ticket_review import audit
    receipt = audit(recipient(),KIND[1],KIND[0])
    spec = case(commit,run)
    code = Path(__file__).resolve().parent

    def mount(path):
        return str(path)+":/work/"+path.name+":ro"

    with ExitStack() as cleanup:
        tag = "proof-"+uuid4().hex
        volume = docker("volume","create",tag)
        cleanup.callback(docker,"volume","rm",volume)

        def launch(svc):
            docker("run","-d","--name",svc,"--network","none","--cpus","1","--memory","256m",
                   "--read-only","--tmpfs","/data:rw,size=32m","-w","/work",
                   "-v",mount(folder/"ticket_sink.py"),IMAGE,"python","-B","ticket_sink.py","/data/db")
            cleanup.callback(docker,"rm","-f",svc)
            return docker("inspect","-f","{{.Id}}",svc)

        def receiver(epoch,orders):
            svc = tag+"-"+str(epoch)
            owner = launch(svc)
            faults = {tuple(o[:3]):"lost_before" if epoch==1 and i in (2,4) else "lost_after"
                      for i,o in enumerate(orders)}
            store = docker("exec",svc,"python","-B","-c",
                f"from ticket_sink import create;print(create('/data/db',{orders!r},{faults!r}))")
            return dict(run=run,epoch=epoch,orders=orders,store=store,origin=sha(owner),svc=svc)

        def close(p):
            scope = ["blue","desk",p["epoch"]]
            current = docker("inspect","-f","{{.Id}}",p["svc"])
            p["observed"] = sha(current)
            raw = docker("exec",current,"python","-B","-c",
                f"from ticket_sink import *;print(json.dumps(fence('/data/db',{p['store']!r},{scope!r})))")
            return json.loads(raw)

        def client(action,p,network=True,exitcode=0):
            target = "container:"+p["svc"] if network else "none"
            data = docker("run","-i","--rm","--network",target,"--cpus","1","--memory","256m",
                 "--read-only","-v",volume+":/state","-w","/work",
                 "-v",mount(code/"recipient_agent.py"),"-v",mount(code/"recipient_book.py"),
                 "-v",mount(folder/"ticket_client.py"),IMAGE,"python","-B","recipient_agent.py",action,
                 payload=p,expected=exitcode)
            return json.loads(data) if not exitcode else exitcode

        def copy(p,label):
            # Use SQLite backup, not a file copy that might omit live WAL frames.
            body = docker("exec",p["svc"],"python","-B","-c",
                """from ticket_sink import *
import base64
with closing(connect('/data/db')) as db,closing(sqlite3.connect('/data/backup')) as clone:
    db.backup(clone)
print(base64.b64encode(Path('/data/backup').read_bytes()).decode())
Path('/data/backup').unlink()
""")
            twin = dict(p,svc=tag+"-"+label)
            instance = launch(twin["svc"])
            docker("exec","-i",instance,"python","-B","-c",
                "import base64,json,sys,pathlib;pathlib.Path('/data/db').write_bytes(base64.b64decode(json.load(sys.stdin)))",
                payload=body)
            return twin

        p = receiver(1,spec["orders"])
        stale = copy(p,"prior")
        trace = dict(spec,kind=receipt,primary=p["store"],crash=client("dispatch",p,exitcode=73))
        trace["open"] = client("recover",p)
        stale["fence"] = close(stale)
        trace["old_copy"] = dict(origin=stale["observed"],manifest=stale["fence"],result=client("recover",stale))
        trace["first"] = p["fence"] = close(p)
        trace["blind"] = client("recover",p,network=False)
        fresh = copy(p,"current")
        fresh["fence"] = close(fresh)
        trace["fresh_copy"] = dict(origin=fresh["observed"],manifest=fresh["fence"])
        trace["known"] = client("recover",fresh)
        trace["repeat"] = client("recover",p)
        trace["review"] = client("review",p)
        trace["stale"] = client("stale",p)
        need(trace["review"]["votes"]==["denied","denied","denied","approved","denied","cancelled"],
             "no new dispatch authority")
        replacement = list(p["orders"][2])
        replacement[3] = 2
        q = receiver(2,[replacement])
        trace["successor"] = q["store"]
        trace["retry"] = client("dispatch",q)
        trace["second"] = q["fence"] = close(q)
        trace["recovered"] = client("recover",q)
        trace["duplicate"] = client("recover",q)
        trace["late"] = client("late",dict(p,late=trace["known"]["probes"][2]))
        trace["conflict"] = client("conflict",dict(p,original=trace["known"]["probes"][1]))
        trace["sealed_again"] = [close(p),close(q)]
        trace["owners"] = [[x["origin"],x["observed"]] for x in (p,q)]
    return trace


if __name__=="__main__":
    from recipient_review import audit
    commit,run = os.environ["GITHUB_SHA"],os.environ["GITHUB_RUN_ID"]
    data = trial(commit,run,Path("serving-source").resolve())
    print(audit(data,commit,run))
    Path("recipient-flow.json").write_text(json.dumps(data,sort_keys=True)+"\n")

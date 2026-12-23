"""Single synthetic tenant order. Supervisor owns fault injection, never supplies model bytes to client."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from shutil import copyfile
from time import monotonic_ns
from uuid import uuid4

from checkpoint_bridge import export_received
from journey_budget import Controller
from journey_ledger import close_stage, initialize, manifest, request_review
from site_live import observe
from site_trial import LOCK, SIDES
from site_window import TTL, compatible
from volume_trial import docker, check

ROOT = Path("export").resolve()
BOOK = "scenario.db"
TMP = ("--tmpfs","/tmp:rw,noexec,nosuid,size=32m,mode=1777")
IMAGE = "usage-lab"


def bootstrap(lines):
    for side in SIDES:
        docker("network","create","--internal","net-"+side)
    client = docker("run","-d","--name","client","--network","net-east",*LOCK,*TMP,IMAGE,"sleep","480")
    docker("network","connect","net-west","client")
    mounts = json.loads(docker("inspect","-f","{{json .Mounts}}","client"))
    binds = [m["Destination"] for m in mounts if m["Type"] in ("bind","volume")]
    check(not binds,"client mounts")
    docker("exec","-i","client","python","-B","journey_node.py","init",stdin=json.dumps(lines))
    return dict(container=client,binds=binds)


def publish(step):
    ids = {}
    for side in SIDES:
        name,volume = "copy-"+side,"site-"+side+":/copy"
        docker("run","--rm","--network","none","-v",str(ROOT/f"{step}.pt")+":/source:ro",
               "-v",volume,IMAGE,"python","-B","-c",
               'from shutil import copyfile;copyfile("/source","/copy/receipt")')
        flag = "interrupt" if step==2 and side=="west" else "clean"
        ids[side] = docker("run","-d","--name",name,"--network","net-"+side,*LOCK,*TMP,
                          "-v",volume+":ro",IMAGE,"python","-B","journey_node.py","serve",flag)
    return ids


def attempt(scope,seq,line,stimulus,allowed,intent=None,observe_intent=None):
    step,obj = line["step"],line["digest"]
    first,_ = observe(scope,seq,obj,allowed,"normal")
    side = first["decision"]["route"]
    key = uuid4().hex

    def control(action,deadline=None):
        cfg = dict(seq=seq,action=action,key=key,expected=obj,expires=deadline)
        code = docker("exec","-i","copy-"+side,"python","-B","site_guard.py","control",
                      stdin=json.dumps(cfg))
        check(int(code)==(201 if action=="reserve" else 200),"control")

    if side:
        control("reserve",first["start"]+2*TTL)
    if stimulus=="disconnect":
        docker("network","disconnect","net-east","client")
    last,peers = observe(scope,seq+1,obj,allowed,"offline" if stimulus=="outage" else "normal")
    armed = compatible(first,last)
    response = None
    if armed:
        control("arm",min(first["start"]+2*TTL,last["start"]+TTL))
        if stimulus=="revoke":
            control("cancel")
    elif side:
        control("cancel")
    preview = dict(step=step,stimulus=stimulus,first=first,last=last,armed=armed,reply=None)
    if observe_intent:
        observe_intent(preview)
    if armed:
        cfg = dict(step=step,intent=intent,tracking=line["name"],key=key,source=peers["client"][side],
                   target=peers["copy-"+side][side])
        response = json.loads(docker("exec","-i","client","python","-B","journey_node.py",
                                     "read",stdin=json.dumps(cfg)))
    return dict(preview,reply=response)


def restore(mode,challenge):
    script = ["journey_restore.py",mode,challenge]
    return json.loads(docker("run","--rm","--network","none","--cpus","2","--memory","4g",
                             "-v",str(Path("received").resolve())+":/export:ro",IMAGE,
                             "python","-Bu",*script,timeout=100))


def experiment(durable=False):
    report = json.loads((ROOT/"trace.json").read_bytes())
    report.update(json.loads(Path("fork-trace.json").read_bytes()))
    lines = manifest(report,report["receiver"],ROOT)
    begin = monotonic_ns()
    initialize(BOOK,lines)
    prefix = sha256((ROOT/"2.pt").read_bytes()[:4096]).hexdigest()
    stages = [close_stage(BOOK,lines,1,[],[])]
    flow = dict(prefix=prefix,lines=lines,start=begin,client=bootstrap(lines),stages=stages,
                attempts=[],endpoints=[])
    scope = uuid4().hex
    # Exogenous changes are independent of the controller. No fault name enters its decisions.
    injected = {(2,1):"disconnect",(2,2):"short",(2,3):"reissue",
                (3,1):"outage",(3,2):"manual",(3,3):"revoke",(3,4):"resume"}
    permissions = {(3,2):(2,False),(3,3):(3,True),(3,4):(5,True)}
    if durable:
        from budget_failover import Driver
        controller = Driver(BOOK,lines,begin,prefix)
        flow["failover"] = controller.proof
    else:
        controller = Controller(lines,begin)
        flow["budget"] = dict(cap=controller.cap,decisions=controller.history)
    for line in lines:
        step = line["step"]
        if step==3:
            docker("network","connect","net-east","client")
        ids = publish(step)
        delivered = False
        while not delivered:
            tick = (step,controller.step_count+1)
            epoch,allowed = permissions.get(tick,(1,True))
            stimulus = injected.get(tick,"normal")
            if durable:
                event,action = controller.window(scope,line,epoch,allowed,stimulus)
            else:
                controller.admit(line,epoch,allowed,monotonic_ns())
                event = attempt(scope,len(flow["attempts"])*2+1,line,stimulus,allowed)
                side = event["first"]["decision"]["route"]
                ledger = (json.loads(docker("exec","copy-"+side,"python","-B","site_guard.py","audit"))
                          if side else dict(grants=[],trace=[]))
                action = controller.finish(event,ledger,prefix)
            flow["attempts"].append(event)
            print(step,event["first"]["seq"],action,flush=True)
            if action=="reissue":
                stages.append(close_stage(BOOK,lines,2,event["reply"]["orders"],[]))
            delivered = action=="advance"
        logs = {k:json.loads(docker("exec","copy-"+k,"python","-B","site_guard.py","audit")) for k in SIDES}
        flow["endpoints"].append(dict(ids=ids,logs=logs))
        docker("rm","-f","copy-east","copy-west")
    orders = json.loads(docker("exec","client","python","-B","checkpoint_client.py","export"))
    flow["orders"] = orders
    stages.append(close_stage(BOOK,lines,3,orders,[]))
    export_received("client",orders)
    copyfile(ROOT/"trace.json","received/trace.json")
    challenges = [request_review(BOOK,4)]
    flow["challenges"] = challenges
    failed = restore("fault",challenges[0])
    flow["first_restore"] = failed
    stages.append(close_stage(BOOK,lines,4,orders,failed))
    challenges.append(request_review(BOOK,5))
    if durable:
        flow["budget"],proofs = controller.retry(challenges[1])
    else:
        flow["budget"]["restore"] = controller.retry_restore(orders,failed)
        proofs = restore("clean",challenges[1])
    try:
        close_stage(BOOK,lines,5,orders,failed)
    except ValueError as exc:
        flow["stale_attempt"] = str(exc)
    else:
        raise RuntimeError("obsolete review was accepted")
    report["proofs"] = proofs
    for _ in range(2):
        stages.append(close_stage(BOOK,lines,5,orders,proofs))
    check(manifest(report,report["receiver"],ROOT)==lines,"source drift")
    flow["end"] = monotonic_ns()
    flow["retention_byte_ns"] = sum(r["size"] for r in lines)*(flow["end"]-begin)
    return dict(report,journey=flow)


if __name__=="__main__":
    Path("journey.json").write_text(json.dumps(experiment(sys.argv[1:]==["--durable"])))

"""Isolated supervisor. Reads authorized by both the latest plan and the file endpoint."""
import json
import os
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from site_path import digest
from site_trial import IMAGE, SCRIPT, LOCK, SIDES, discover
from site_window import TTL, compatible, decide, exposition
from volume_trial import docker, check

GUARD = ("-v",str(Path("site_guard.py").resolve())+":/guard.py:ro")
CASES = ("parallel","cut","west","loss","still_offline","recovery",
         "rejoin","pressure","late_revoke","manual","resume")


def bootstrap(archive):
    for side in SIDES:
        docker("network","create","--internal","net-"+side)
        docker("run","--rm","-i","--network","none","-v","site-"+side+":/copy",IMAGE,
               "python","-c",'import sys,pathlib;pathlib.Path("/copy/receipt").write_bytes(sys.stdin.buffer.read())',
               stdin=archive.decode())
        docker("run","-d","--name","copy-"+side,"--network","net-"+side,*LOCK,*SCRIPT,*GUARD,
               "--tmpfs","/tmp:rw,noexec,nosuid,size=8m,mode=1777","-v","site-"+side+":/copy:ro",
               IMAGE,"python","-B","/guard.py","serve")
    docker("run","-d","--name","client","--network","net-east",*LOCK,*SCRIPT,*GUARD,
           IMAGE,"sleep","420")
    docker("network","connect","net-west","client")


def observe(scope,seq,expected,allowed,stress):
    start = monotonic_ns()
    inventory,peers = discover(scope)
    payload = exposition(seq,inventory,expected,stress)
    observed = json.loads(docker("exec","-i","monitor","python","-B",
        "/work/observability/site_monitor.py","collect",stdin=json.dumps(payload)))
    end = monotonic_ns()
    decision = decide(seq,inventory,observed,expected,allowed,end-start)
    return dict(seq=seq,start=start,end=end,inventory=inventory,monitor=observed,
                decision=decision,allowed=allowed),peers


def execute(scope,case,index,expected):
    seq = 2*index+1
    allowed = case!="manual"
    if case=="rejoin":
        docker("network","connect","net-east","client")
    first,_ = observe(scope,seq,expected,allowed,"offline" if case=="still_offline" else "normal")
    side = first["decision"]["route"]
    permit = uuid4().hex

    def control(action,**args):
        config = dict(key=permit,seq=seq,action=action,**args)
        code = docker("exec","-i","copy-"+side,"python","-B","/guard.py","control",
                      stdin=json.dumps(config))
        check(int(code)==(201 if action=="reserve" else 200),"permission transition")

    if side:
        control("reserve",expected=expected,expires=first["start"]+2*TTL)
    if case=="cut":
        docker("network","disconnect","net-east","client")
    stress = {"loss":"offline","still_offline":"offline","pressure":"rebuild"}.get(case,"normal")
    last,peers = observe(scope,seq+1,expected,allowed,stress)
    armed = compatible(first,last)
    if side:
        if armed:
            control("arm",expires=min(first["start"]+2*TTL,last["start"]+TTL))
        if not armed or case=="late_revoke":
            control("cancel")
    # The two rejection probes explicitly try a cancelled reservation on a still-connected link.
    kind = "dispatch" if armed else "probe" if side and case in ("loss","pressure") else "none"
    replies = []
    if kind!="none":
        args = dict(permit=permit,source=peers["client"][side],target=peers["copy-"+side][side],
                    count=2 if case=="parallel" else 1)
        check(args["source"] and args["target"],"missing bound address")
        replies = json.loads(docker("exec","-i","client","python","-B","/guard.py","fetch",
                                    stdin=json.dumps(args)))
    return dict(case=case,first=first,last=last,armed=armed,kind=kind,replies=replies)


def run():
    archive = Path("examples/fork-51300143809.json").read_bytes()
    bootstrap(archive)
    expected,scope = digest(archive),uuid4().hex
    frames = []
    for i,case in enumerate(CASES):
        frames.append(execute(scope,case,i,expected))
        f = frames[-1]
        print(case,f["first"]["decision"]["route"],f["last"]["decision"]["route"],
              f["kind"],[r["status"] for r in f["replies"]],flush=True)
    servers = {k:json.loads(docker("exec","copy-"+k,"python","-B","/guard.py","audit")) for k in SIDES}
    return dict(commit=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"],
                archive=expected,frames=frames,servers=servers,release=False)


if __name__=="__main__":
    Path("window.json").write_text(json.dumps(run()))

"""Runner controls two internal networks. The docker socket is never mounted in a workload."""
import json
import os
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from site_path import choose, digest
from volume_trial import docker, check

IMAGE = "python:3.11-slim"
SCRIPT = ("-v",str(Path("site_path.py").resolve())+":/probe.py:ro")
SIDES = ("east","west")
LOCK = ("--read-only","--cap-drop","ALL","--security-opt","no-new-privileges",
        "--memory","128m","--cpus","0.5","--user","65534:65534")


def inspect(name,peers,scope):
    links = json.loads(docker("inspect","-f","{{json .NetworkSettings.Networks}}",name))
    macs = {k:links["net-"+k]["MacAddress"] for k in SIDES if "net-"+k in links}
    check(set(links)=={"net-"+k for k in macs},"unexpected network")
    peers[name] = {k:links["net-"+k]["IPAddress"] for k in macs}
    config = dict(ports=macs,scope=scope,server=name!="client")
    report = json.loads(docker("exec","-i",name,"python","-B","/probe.py","probe",
                               stdin=json.dumps(config)))
    if name!="client":
        mounts = json.loads(docker("inspect","-f","{{json .Mounts}}",name))
        m, = [m for m in mounts if m["Destination"]=="/copy" and m["Type"]=="volume"]
        report.update(volume=m["Name"],read_only=not m["RW"])
    return report

def discover(scope):
    peers = {}
    start = monotonic_ns()
    frame = dict(client=inspect("client",peers,scope),
                 services={k:inspect("copy-"+k,peers,scope) for k in SIDES})
    frame["age_ms"] = (monotonic_ns()-start+999999)//1000000
    return frame,peers


def run():
    archive = Path("examples/fork-51300143809.json").read_bytes()
    expected = digest(archive)
    scope = uuid4().hex
    frames = []

    def server(side,volume):
        docker("run","-d","--name","copy-"+side,"--network","net-"+side,*LOCK,*SCRIPT,
               "-v",volume+":/copy:ro",IMAGE,"python","-B","-m","http.server","8081",
               "--directory","/copy")

    def sample(case,allowed=True,cut=False):
        frame,peers = discover(scope)
        decision = choose(frame,expected,allowed)
        route = decision["route"]
        if cut:
            docker("network","disconnect","net-east","client")
        outcome = None
        if route:
            args = dict(source=peers["client"][route],target=peers["copy-"+route][route])
            check(all(args.values()),"missing address")
            outcome = json.loads(docker("exec","-i","client","python","-B","/probe.py","fetch",
                                        stdin=json.dumps(args)))
        frames.append(dict(case=case,authorized=allowed,inventory=frame,
                           decision=decision,outcome=outcome))

    for side in SIDES:
        docker("network","create","--internal","net-"+side)
        docker("run","--rm","-i","--network","none","-v","site-"+side+":/copy",IMAGE,
               "python","-c",'import sys,pathlib;pathlib.Path("/copy/receipt").write_bytes(sys.stdin.buffer.read())',
               stdin=archive.decode())
        server(side,"site-"+side)
    docker("run","-d","--name","client","--network","net-east",*LOCK,*SCRIPT,IMAGE,"sleep","300")
    docker("network","connect","net-west","client")
    sample("normal")
    sample("cut_after_choice",cut=True)
    sample("rediscover")
    docker("rm","-f","copy-west")
    server("west","site-east")
    sample("wrong_mount")
    docker("rm","-f","copy-west")
    server("west","site-west")
    sample("manual_hold",False)
    docker("network","connect","net-east","client")
    sample("restored")
    return dict(commit=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"],
                archive=expected,frames=frames,release=False)


if __name__=="__main__":
    Path("discovery.json").write_text(json.dumps(run()))

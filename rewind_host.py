"""Three disposable containers with three retained local Docker volumes."""
import json
import os
from pathlib import Path
import subprocess

from rewind_review import check


def docker(*args):
    return subprocess.check_output(["docker",*args],text=True,timeout=120).strip()


def run():
    mounts = {}
    nodes = []
    results = {}
    try:
        for folder in ("history","external","sender"):
            mounts["/"+folder] = docker("volume","create")
        flags = [f for name,volume in mounts.items() for f in ("--mount","type=volume,src="+volume+",dst="+name)]
        for phase in ("record","rollback","restore"):
            uid = docker("create","--network","none","--read-only","--memory=256m","--cpus=1",
                         "--mount","type=bind,src="+str(Path.cwd())+",dst=/code,readonly",
                         *flags,"-w","/code","python:3.11-slim","python","-B","journal_rewind.py",phase)
            try:
                results[phase] = json.loads(docker("start","-a",uid))
                info, = json.loads(docker("inspect",uid))
                nodes.append(dict(phase=phase,id=info["Id"],exit=info["State"]["ExitCode"],
                                  network=info["HostConfig"]["NetworkMode"],
                                  mounts={m["Destination"]:m["Name"] for m in info["Mounts"]
                                          if m["Type"]=="volume" and m["RW"]}))
            finally:
                docker("rm","-f",uid)
        rev = os.environ["GITHUB_SHA"]
        key = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
        data = dict(commit=rev,run=key,nodes=nodes,results=results)
        Path("rewind.json").write_text(json.dumps(data,sort_keys=True))
        print(check(data,rev,key))
    finally:
        for name in mounts.values():
            docker("volume","rm",name)


if __name__=="__main__":
    run()

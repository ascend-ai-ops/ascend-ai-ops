"""Paired builds on a hosted CPU. Never publish the images or the model fixture."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns
from uuid import uuid4

from volume_trial import docker


def build(role):
    tag = "probe-"+role
    instructions = Path("files.Dockerfile").read_bytes()+Path("recovery_cpu.Dockerfile").read_bytes()
    begin = monotonic_ns()
    subprocess.run(["docker","build","--no-cache","--build-arg","RECOVERY_ONLY="+str(int(role=="reader")),
                    "-t",tag,"-f","-","."],input=instructions,timeout=240,check=True)
    end = monotonic_ns()
    info, = json.loads(docker("image","inspect",tag))
    return dict(role=role,tag=tag,identity=info["Id"],size=info["Size"],begin=begin,end=end,
                recipe=sha256(instructions).hexdigest())


def run(order):
    if order not in ("trainer","reader"):
        raise ValueError("order")
    roles = [order,"trainer" if order=="reader" else "reader"]
    run_id = os.environ["GITHUB_RUN_ID"]
    commit = os.environ["GITHUB_SHA"]
    docker("pull","python:3.11-slim",timeout=120)
    base = docker("image","inspect","--format","{{.Id}}","python:3.11-slim")
    built = [build(role) for role in roles]
    volume = "fixture-"+uuid4().hex
    docker("volume","create",volume)
    task = Path("image_workload.py").read_text()
    limits = ["--rm","-i","--network","none","--cpus","2","--memory","4g","--read-only",
              "--tmpfs","/tmp:rw,noexec,nosuid,size=64m,mode=1777","--security-opt","no-new-privileges"]
    try:
        files = json.loads(docker("run",*limits,"-v",volume+":/replica","probe-trainer","python","-B","-",
                                  "produce",stdin=task,timeout=80))
        request = dict(anchor=commit,challenge=run_id+"-"+order,files=files)
        for item in built:
            item["started"] = monotonic_ns()
            item["checks"] = json.loads(docker("run",*limits,"--user","65534:65534","--cap-drop","ALL",
                         "-v",volume+":/replica:ro","-e","LAB_REQUEST="+json.dumps(request),
                         item["identity"],"python","-B","-","check",stdin=task,timeout=80))
            item["ended"] = monotonic_ns()
    finally:
        docker("volume","rm",volume)
    return dict(run=run_id,commit=commit,order=order,base=base,files=files,builds=built,release=False)


if __name__=="__main__":
    Path("image-"+sys.argv[1]+".json").write_text(json.dumps(run(sys.argv[1])))

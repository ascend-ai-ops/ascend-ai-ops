"""Coordinator. Container wall time includes startup, warmup and JSON generation."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
from holdout import design
from proposal import propose

plan=json.loads(Path("seal.json").read_text())
if plan!=propose() or plan["gate"]["stable"]["mode"]!="experiment":
    raise ValueError("proposal changed")
seed=secrets.randbits(52)
runs=[]
for group in design(seed):
    for arm in group["order"]:
        mode=plan["selected"].get(arm,plan["start"])
        name="held-"+group["case"]+"-"+arm.lower()
        path=Path(name+".json")
        args=["docker","run","--name",name,"--network","none","--memory=4g","--cpu-period=10000",
              "--cpu-quota="+str(group["quota"]),"-e","GITHUB_SHA","-e","GC_MODE="+mode,
              "-e","CASE="+group["case"],"-e","SEED="+str(seed),"-e","CELLS="+json.dumps(group["cells"]),
              "lab","python","-B","holdout_runner.py"]
        try:
            start=time.monotonic_ns()
            subprocess.run(args,timeout=90,check=True)
            end=time.monotonic_ns()
            subprocess.run(["docker","cp",name+":/lab/receipt.json",str(path)],check=True)
            runs.append(dict(arm=arm,elapsed=end-start,receipt=json.loads(path.read_text())))
        finally:
            subprocess.run(["docker","rm","-f",name],check=False)
Path("held.json").write_text(json.dumps(dict(commit=os.environ["GITHUB_SHA"],seed=seed,
    run=os.environ["GITHUB_RUN_ID"],plan=plan,runs=runs,release=False)))

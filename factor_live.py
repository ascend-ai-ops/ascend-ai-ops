"""Five treatments per block. Only the driver knows the future arrival table."""
import json
import os
from pathlib import Path
import secrets
import ray
import torch
from factor_protocol import blocks,flags
from slot_live import Worker,get,window
from slot_protocol import sha


def experiment(fixed,sample):
    seed = secrets.randbits(48)
    online,shared = Worker.remote("online"),Worker.remote("shared")
    workers = get([online.identity.remote(),shared.identity.remote()])
    remaining = ray.available_resources().get("CPU",0)
    rows = []
    for case in blocks(seed,sample):
        trials = []
        for mode in case["order"]:
            params = flags(mode)
            row = window(case,case["arm"],online,shared,**params)
            row.update(mode=mode,prioritize=params["prioritize"])
            trials.append(row)
        rows.append(dict(input=sha(case),trials=trials))
    return dict(seal=sha(fixed),sample=sample,seed=seed,workers=workers,rows=rows,
                release=False,remaining=remaining,quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                runtime=[torch.__version__,ray.__version__])


if __name__=="__main__":
    ray.init(num_cpus=3,include_dashboard=False,object_store_memory=128*1024**2)
    try:
        fixed = json.loads(Path("/seal.json").read_bytes())
        report = experiment(fixed,os.environ["SAMPLE"])
        Path("/tmp/result.json").write_text(json.dumps(report,separators=(",",":")))
    finally:
        ray.shutdown()

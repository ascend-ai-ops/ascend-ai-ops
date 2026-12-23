"""Runs inside an isolated image. Only the trainer can write the synthetic fixture."""
from hashlib import sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns

from recovery_node import consume
from recovery_profile import calibrate, hardware, configure


def produce(root):
    from io import BytesIO
    import torch
    from file_live import capture
    from lease_worker import initial, train
    policy = initial()
    files = []
    for i in range(1,4):
        train(policy)
        buffer = BytesIO()
        torch.save(capture(policy),buffer)
        data = buffer.getvalue()
        (root/f"{i}.pt").write_bytes(data)
        files.append([len(data),sha256(data).hexdigest()])
    return files


def test(root,request):
    import torch
    configure(torch)
    installed = {d.metadata["Name"].lower():d.version for d in distributions()}
    t0 = monotonic_ns()
    identity = hardware(torch)
    rows = calibrate()
    t1 = monotonic_ns()
    result = consume(root,request)
    t2 = monotonic_ns()
    return dict(identity=identity,rows=rows,result=result,measure=[t1-t0,t2-t1],
                packages=len(installed),numpy=installed["numpy"],ray=installed.get("ray"))


if __name__=="__main__":
    root = Path("/replica")
    if sys.argv[1]=="produce":
        print(json.dumps(produce(root)))
    else:
        print(json.dumps(test(root,json.loads(os.environ["LAB_REQUEST"]))))

"""Train one isolated four-update job or resume an already qualified synthetic checkpoint."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns, process_time_ns

import torch
from lease_worker import initial, restore, train, validate_loaded
from order_compat import PINNED
from recovery_profile import observation


def snapshot(policy):
    buff = BytesIO()
    torch.save(dict(version=policy.version,model=policy.model.state_dict(),
                    adam=policy.optimizer.state_dict(),rng=torch.get_rng_state()),buff)
    return buff.getvalue()


def costs(wall,cpu):
    return [monotonic_ns()-wall,process_time_ns()-cpu]


def training():
    wall,cpu = monotonic_ns(),process_time_ns()
    policy = initial()
    measures = [costs(wall,cpu)]
    rows = []
    for n in range(1,5):
        train(policy)
        rows.append(observation(policy))
        if n==2:
            payload = snapshot(policy)
        measures.append(costs(wall,cpu))
    return rows,payload,measures


def resume(blob):
    wall,cpu = monotonic_ns(),process_time_ns()
    policy = initial()
    def read():
        return torch.load(BytesIO(blob),map_location="cpu",weights_only=True)
    restore(policy,read(),2)
    validate_loaded(policy,read())
    rows = [observation(policy)]
    for _ in range(2):
        train(policy)
        rows.append(observation(policy))
    return dict(rows=rows,elapsed=costs(wall,cpu),bytes=len(blob),digest=sha256(blob).hexdigest())


def identity():
    cpu = next(r.split(":",1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
               if r.startswith("model name"))
    return dict(cpu=cpu,boot=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
                torch=torch.__version__,dispatch=torch.backends.cpu.get_cpu_capability(),
                threads=torch.get_num_threads(),math=torch.backends.cuda.math_sdp_enabled(),
                mkldnn=torch.backends.mkldnn.enabled,fastpath=torch.backends.mha.get_fastpath_enabled(),
                flash=torch.backends.cuda.flash_sdp_enabled(),mkl=os.environ.get("MKL_CBWR"),
                source={file:sha256(Path(file).read_bytes()).hexdigest() for file in PINNED})


def execute(stage,mode,folder):
    base = dict(run=os.environ["TRIAL"],commit=os.environ["GITHUB_SHA"],site=os.environ["SITE"],mode=mode)
    if stage=="resume":
        path = Path("/transfer")/(mode+".pt")
        manifest = json.loads((folder/"gate.json").read_bytes())["inputs"][mode]
        if not manifest["allowed"]:
            raise PermissionError("transfer was not admitted")
        data = path.read_bytes()
        if len(data)!=manifest["bytes"] or sha256(data).hexdigest()!=manifest["digest"]:
            raise ValueError("wrong checkpoint")
        from checkpoint_start import pairs
        baseline = resume(data)
        row = dict(base,**baseline,identity=identity(),comparison=pairs(data,baseline["rows"]))
    else:
        rows,blob,elapsed = training()
        row = dict(base,rows=rows,elapsed=elapsed,identity=identity(),
                   digest=sha256(blob).hexdigest(),bytes=len(blob))
        if base["site"]=="source" and stage=="first":
            (folder/(mode+".pt")).write_bytes(blob)
    (folder/(mode+"-"+stage+".json")).write_text(json.dumps(row,sort_keys=True))


if __name__=="__main__":
    execute(sys.argv[1],sys.argv[2],Path("/out"))

"""Measure numerical repeatability under CPU dispatch settings on one lab host."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from cpu_sequence import SequencePolicy, fingerprint
from lease_worker import train


def measure(folder):
    torch.set_num_threads(1)
    policy = SequencePolicy()
    generated = fingerprint(policy.model)
    start = Path(folder).parent/"initial.pt"
    if Path(folder).name == "native":
        torch.save(policy.model.state_dict(),start)
    else:
        policy.model.load_state_dict(torch.load(start,map_location="cpu",weights_only=True))
    stages = [fingerprint(policy.model)]
    policy.supervised()
    stages.append(fingerprint(policy.model))
    for _ in range(6):
        train(policy)
        stages.append(fingerprint(policy.model))
    params = torch.cat([p.detach().reshape(-1) for p in policy.model.parameters()])
    if not torch.isfinite(params).all():
        raise ValueError("invalid parameters")
    torch.save(params,folder)
    print(json.dumps(dict(generated=generated, stages=stages, evaluation=policy.evaluate(),
                          capability=torch.backends.cpu.get_cpu_capability(),
                          threads=torch.get_num_threads())))


def compare(folder):
    settings = {
        "native":{},
        "repeat":{},
        "aten":{"ATEN_CPU_CAPABILITY":"default"},
        "mkl":{"MKL_CBWR":"COMPATIBLE"},
        "both":{"ATEN_CPU_CAPABILITY":"default","MKL_CBWR":"COMPATIBLE"},
    }
    trials = {}
    for name,options in settings.items():
        dest = Path(folder)/name
        env = {k:v for k,v in os.environ.items() if k not in settings["both"]}
        raw = subprocess.check_output([sys.executable,"-B",__file__,str(dest)],
                                      env=dict(env,**options),timeout=45)
        trial = json.loads(raw)
        values = torch.load(dest,map_location="cpu",weights_only=True)
        if name == "native":
            reference = values
        diff = (values.double()-reference.double()).abs()
        trial.update(options=options, changed=int((diff>0).sum()), max_abs=diff.max().item())
        trials[name] = trial
    config = torch.__config__.show()
    return dict(commit=os.environ.get("GITHUB_SHA","local"), machine=platform.machine(),
                torch=torch.__version__, build=sha256(config.encode()).hexdigest(),
                mkl=torch.backends.mkl.is_available(), python=platform.python_version(),
                elements=reference.numel(), trials=trials, release=False)


if __name__ == "__main__":
    if len(sys.argv)>1:
        measure(sys.argv[1])
    else:
        with TemporaryDirectory() as folder:
            data = compare(folder)
            Path("repeat.json").write_text(json.dumps(data))

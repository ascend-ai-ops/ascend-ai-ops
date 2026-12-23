"""Observe the first supervised batch of the pinned training path, without replacing it."""
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

SETTINGS = {"native":{},"repeat":{},"plain":{},"aten":{"ATEN_CPU_CAPABILITY":"default"},
            "mkl":{"MKL_CBWR":"COMPATIBLE"},
            "both":{"ATEN_CPU_CAPABILITY":"default","MKL_CBWR":"COMPATIBLE"}}


def measure(name,folder):
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from cpu_sequence import SequencePolicy, fingerprint, prompts, target
    from lease_worker import train
    torch.set_num_threads(1)
    obj = SequencePolicy()
    model = obj.model
    generated = fingerprint(model)
    initial = folder/"initial.pt"
    if name=="native":
        torch.save(model.state_dict(),initial)
    model.load_state_dict(torch.load(initial,map_location="cpu",weights_only=True))
    start = fingerprint(model)
    x = prompts(False)
    batch = torch.cat((x,target(x)[:,:1]),dim=1)
    sections = {}

    def capture(key,tensor):
        if key not in sections:
            sections[key] = tensor.detach().float().cpu().contiguous().clone().reshape(-1)

    def weights():
        return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    def post(optimizer,args,kwargs):
        if "update" in sections:
            return
        params = list(model.parameters())
        capture("gradient",torch.cat([p.grad.reshape(-1) for p in params]))
        for field in ("exp_avg","exp_avg_sq"):
            capture(field,torch.cat([optimizer.state[p][field].reshape(-1) for p in params]))
        capture("update",weights())

    def forward(key):
        def callback(module,args,value):
            if key in sections:
                return
            capture(key,value[0] if key=="attention" else value)
            if key=="logits":
                def backward(gradient):
                    capture("logit_grad",gradient)
                value.register_hook(backward)
        return callback

    handles = []
    if name!="plain":
        capture("initial",weights())
        capture("input",batch)
        layer = model.block
        handles.append(layer.register_forward_pre_hook(lambda m,args:capture("embedding",args[0])))
        for key,module in (("attention",layer.self_attn),("norm1",layer.norm1),
                           ("linear1",layer.linear1),("linear2",layer.linear2),
                           ("norm2",layer.norm2),("logits",model.output)):
            handles.append(module.register_forward_hook(forward(key)))
        handles.append(register_optimizer_step_post_hook(post))
    losses = obj.supervised()
    for handle in handles:
        handle.remove()
    stages = [start,fingerprint(model)]
    if name!="plain":
        capture("supervised",weights())
    for i in range(3):
        train(obj)
        stages.append(fingerprint(model))
        if name!="plain":
            capture(f"policy-{i+1}",weights())
    manifest = {}
    with (folder/(name+".bin")).open("wb") as output:
        for key,t in sections.items():
            if not torch.isfinite(t).all():
                raise ValueError("nonfinite trace")
            payload = t.numpy().tobytes()
            output.write(payload)
            manifest[key] = [t.numel(),sha256(payload).hexdigest()]
    return dict(generated=generated,capability=torch.backends.cpu.get_cpu_capability(),
                stages=stages,losses=losses,evaluation=obj.evaluate(),sections=manifest,
                threads=torch.get_num_threads())


def run(out):
    import torch
    results = {}
    with TemporaryDirectory() as tmp:
        for name,options in SETTINGS.items():
            env = {k:v for k,v in os.environ.items() if k not in SETTINGS["both"]}
            env.update(options)
            if name!="plain":
                env["MKL_VERBOSE"]="1"
            log = subprocess.check_output([sys.executable,"-B",__file__,name,tmp],
                                          env=env,timeout=65,text=True)
            trial = json.loads(next(s[6:] for s in log.splitlines() if s.startswith("TRACE ")))
            lines = [s for s in log.splitlines() if s.startswith("MKL_VERBOSE ")]
            header = next((s for s in lines if "Intel" in s or "oneMKL" in s),"")
            counts = Counter(match[1] for line in lines
                             if (match:=re.match(r"MKL_VERBOSE ([a-zA-Z0-9_]+)\(",line)))
            trial.update(options=options,mkl_header=header[:300],calls=dict(counts))
            results[name] = trial
            if name!="plain":
                (out/(name+".bin")).write_bytes((Path(tmp)/(name+".bin")).read_bytes())
    library = Path(torch.__file__).parent/"lib/libtorch_cpu.so"
    lib = library if library.is_file() else library.with_suffix(".dylib")
    with lib.open("rb") as f:
        binary = file_digest(f,"sha256").hexdigest()
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    data = dict(schema=1,commit=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"],
                tag=os.environ["SITE"],cpu=cpu,arch=platform.machine(),image=os.environ["IMAGE"],
                python=platform.python_version(),torch=torch.__version__,lib=binary,
                config=sha256(torch.__config__.show().encode()).hexdigest(),
                trainer=sha256(Path("cpu_sequence.py").read_bytes()).hexdigest(),
                harness=sha256(Path("cpu_harness.py").read_bytes()).hexdigest(),
                trials=results,release=False)
    (out/"trace.json").write_text(json.dumps(data))


if __name__=="__main__":
    if len(sys.argv)==3:
        print("TRACE "+json.dumps(measure(sys.argv[1],Path(sys.argv[2]))),flush=True)
    else:
        run(Path("/out"))

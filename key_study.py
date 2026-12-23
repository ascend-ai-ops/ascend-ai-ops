"""Three-policy-step CPU experiment. No change to the upstream training defaults."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory


def measure(folder,arm):
    import torch
    from cpu_sequence import SequencePolicy, fingerprint
    from cpu_harness import execute
    torch.set_num_threads(1)
    p = SequencePolicy()
    model = p.model
    start = folder/"initial.pt"
    if arm=="native":
        torch.save(model.state_dict(),start)
    model.load_state_dict(torch.load(start,map_location="cpu",weights_only=True))
    offset = 0
    layout = []
    for label,tensor in model.named_parameters():
        layout.append([label,offset,list(tensor.shape)])
        offset += tensor.numel()
    attention = model.block.self_attn
    width = attention.embed_dim
    bias = attention.in_proj_bias
    if bias.shape!=(3*width,) or torch.count_nonzero(bias).item():
        raise ValueError("expected zero-initialized packed QKV bias")
    peaks = []
    def watch(g):
        peaks.append(g[width:2*width].abs().max().item())
        if arm.endswith("_zero"):
            return torch.cat((g[:width],torch.zeros_like(g[width:2*width]),g[2*width:]))
        return None
    if arm!="plain":
        bias.register_hook(watch)
    initial = fingerprint(model)
    losses = p.supervised()
    scores = [p.evaluate()]
    sampled = []
    for _ in range(3):
        batch,behavior = p.sample()
        sampled.append(sha256(json.dumps(list(batch),separators=(",",":")).encode()).hexdigest())
        # The checkpoint digest is expected to change. Compare actual actions separately.
        actions = sha256(json.dumps(batch[3],separators=(",",":")).encode()).hexdigest()
        result = p.update(batch,execute(batch),behavior)
        if result[0]!="updated":
            raise ValueError("off policy")
        sampled[-1] = [sampled[-1],actions,result[2]]
        scores.append(p.evaluate())
    flat = torch.cat([t.detach().reshape(-1) for t in model.parameters()])
    if not torch.isfinite(flat).all():
        raise ValueError("nonfinite")
    raw = flat.numpy().tobytes()
    (folder/(arm+".bin")).write_bytes(raw)
    return dict(layout=layout,initial=initial,losses=losses,scores=scores,sampled=sampled,
                width=width,heads=attention.num_heads,steps=len(peaks),key_grad_max=max(peaks,default=0.),
                key_nonzero=int(torch.count_nonzero(bias[width:2*width]).item()),
                flat=sha256(raw).hexdigest(),threads=torch.get_num_threads())


def run(out):
    import torch
    settings = ("native","plain","native_zero","mkl","mkl_zero")
    arms = {}
    with TemporaryDirectory() as tmp:
        for name in settings:
            env = {k:v for k,v in os.environ.items() if k not in ("MKL_CBWR","ATEN_CPU_CAPABILITY")}
            if name.startswith("mkl"):
                env["MKL_CBWR"]="COMPATIBLE"
            arms[name] = json.loads(subprocess.check_output([sys.executable,"-B",__file__,tmp,name],
                                                            env=env,timeout=60))
            arms[name]["mkl"] = env.get("MKL_CBWR")
            (out/(name+".bin")).write_bytes((Path(tmp)/(name+".bin")).read_bytes())
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                   if s.startswith("model name"))
    lib = Path(torch.__file__).parent/"lib/libtorch_cpu.so"
    with (lib if lib.exists() else lib.with_suffix(".dylib")).open("rb") as f:
        binary = file_digest(f,"sha256").hexdigest()
    report = dict(run=os.environ["GITHUB_RUN_ID"],commit=os.environ["GITHUB_SHA"],
                  tag=os.environ["SITE"],image=os.environ["IMAGE"],cpu=cpu,lib=binary,
                  torch=torch.__version__,trainer=sha256(Path("cpu_sequence.py").read_bytes()).hexdigest(),
                  harness=sha256(Path("cpu_harness.py").read_bytes()).hexdigest(),arms=arms,release=False)
    (out/"key.json").write_text(json.dumps(report))


if __name__=="__main__":
    if len(sys.argv)==3:
        print(json.dumps(measure(Path(sys.argv[1]),sys.argv[2])))
    else:
        run(Path("/out"))

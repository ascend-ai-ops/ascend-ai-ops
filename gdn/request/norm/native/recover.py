"""Rebuild only the producer tensors of the archived normalization run."""
import ast
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace

import torch

os.environ["TRITON_INTERPRET"] = "1"
HERE = Path(__file__).resolve().parent
NORM = HERE.parent
GDN = NORM.parents[1]
ARCH = platform.machine()
sys.path[:0] = [str(NORM), str(NORM.parent / "recurrent"), str(GDN / "ascendc")]
import consumer
from replay import build, data, gate_reference
from project import digest


def projector():
    path = NORM.parent / "request.py"
    fn, = [n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) == "project"]
    env = dict(torch=torch, ct=ct, data=data, gate_reference=gate_reference)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
    return env["project"]


@torch.no_grad()
def recover(tmp, folder):
    record = json.loads((NORM / "evidence" / ARCH / "norm.json").read_text())
    v = record["variants"]["single"]
    assert v["steps"] == record["variants"]["host"]["steps"]
    meta = json.loads((GDN / "evidence" / ARCH / "ascendc.json").read_text())["live"]
    assert record["gate"] == meta["sha256"]
    launch = build(GDN / "bridge" / ARCH, tmp, "live", meta)
    impl = consumer.module(tmp, False)
    project = projector()
    assert consumer.ORIGINAL == v["recurrence"]["recurrent"]["source_sha256"]
    # Same packed state page and padding as the archived launch.
    state = torch.zeros((4, 32 * 128 * 128 + 13), dtype=torch.float32)
    cache = state[:, :-13].view(4, 32, 128, 128)
    index = torch.tensor([3], dtype=torch.int32)
    for i, item in enumerate(v["recurrence"]["normalization"]):
        offset, n = item["offset"], item["tokens"]
        if i:
            tokens = torch.tensor([v["steps"][i-1]["channel"]], dtype=torch.int32)
        else:
            tokens = torch.arange(64*96, dtype=torch.int32).view(64, 96)[2, :64]
        b = SimpleNamespace(num_tokens=n, input_ids=tokens, positions=torch.arange(offset, offset+n))
        g, beta = project(launch, b)
        q, k, value = consumer._projections(offset, n)
        out, pages = impl.fused_recurrent_gated_delta_rule_fwd(
            q[:, :16].contiguous()[None], k[:, :16].contiguous()[None], value[None],
            g[None], beta[None], consumer.SCALE, cache if i else cache[3].unsqueeze(0),
            inplace_final_state=bool(i), ssm_state_indices=index if i else None, use_qk_l2norm_in_kernel=True)
        if not i:
            cache[3].copy_(pages[-1])
        x = out[0].contiguous()
        assert x.shape == (n, 32, 128) and digest(x) == item["x"], (offset, digest(x), item["x"])
        (folder / f"x-{offset}.bf16").write_bytes(x.view(torch.uint8).numpy().tobytes())
        print("matched", offset, item["x"][:10], flush=True)
        del out, pages
    assert i == 15


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        recover(Path(tmp), folder)

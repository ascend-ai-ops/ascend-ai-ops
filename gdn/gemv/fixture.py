"""Single-token BF16 dense MLP handoff for all backends. Synthetic weights only."""
import ast
import __future__
from functools import lru_cache
import hashlib
import subprocess
from types import SimpleNamespace

import torch
from torch.nn import functional as F

VLLM = "82b186332050086d6d5abc711168eef352d83d9a"
HIDDEN, MID = 2560, 9216
MLP = "vllm/model_executor/models/qwen3_moe.py"
ACT = "vllm/model_executor/layers/fusion/fused_act_quant.py"
DIGESTS = {
    MLP: "a9591a8f1c9f2c58bfbebd9e3060979648a0367a0cfd24e01e8ea4acbb96e865",
    ACT: "aec82e87737ed3f7f6bb75822fbdf5c70ad7354ad701aacc23ed8618b09fde50",
}


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def source(path):
    url = f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM}/{path}"
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
    if hashlib.sha256(data).hexdigest() != DIGESTS[path]:
        raise ValueError(path)
    return ast.parse(data)


@lru_cache(maxsize=1)
def forward():
    # Extract the actual non-expert consumer. This fixture has neither
    # quantization nor a Humming backend. Bind both availability queries to None.
    layer, = [n for n in source(MLP).body if getattr(n, "name", None) == "Qwen3MoeMLP"]
    fn, = [f for f in layer.body if getattr(f, "name", None) == "forward"]
    act, = [n for n in source(ACT).body if getattr(n, "name", None) == "maybe_fused_act_quant"]
    env = dict(get_input_quant_key=lambda linear: None, maybe_humming_act_quant=lambda *a: None, F=F)
    exec(compile(ast.Module(body=[act, fn], type_ignores=[]), MLP, "exec",
                 flags=__future__.annotations.compiler_flag), env)
    return env["forward"]


def samples(shape, seed, bound, divisor):
    raw = torch.randint(-bound, bound + 1, shape, generator=torch.Generator().manual_seed(seed), dtype=torch.int16)
    return (raw.float() / divisor).bfloat16()


@lru_cache(maxsize=1)
def projections():
    # 2560 * 31 * 15 < 2**24, with a common power-of-two denominator.
    # All permutations of FP32 dot accumulation are exact for this fixture.
    return samples((HIDDEN,), 30, 31, 64), samples((2 * MID, HIDDEN), 31, 15, 512)


@lru_cache(maxsize=1)
def down_weight():
    return samples((HIDDEN, MID), 32, 15, 1024)


def round_bf16(x, rounding):
    if rounding == "rne":
        return x.bfloat16()
    if rounding == "truncate":
        bits = (x.float().contiguous().view(torch.int32) >> 16).to(torch.int16)
        return bits.view(torch.bfloat16)
    raise ValueError(rounding)


@lru_cache(maxsize=1)
def logits():
    x, w = projections()
    return F.linear(x.float(), w.float())


def swiglu(y, rounding):
    gate, up = y.float().chunk(2, dim=-1)
    return round_bf16(gate / (1 + (-gate).exp()) * up, rounding)


def down(y):
    return F.linear(y, down_weight())


def consume(projected, rounding="rne"):
    if not __debug__:
        raise RuntimeError("assertions required")
    assert projected.shape == (MID,) and projected.dtype == torch.bfloat16 and projected.device.type == "cpu"
    x, _ = projections()
    layer = SimpleNamespace(gate_up_proj=lambda z: (round_bf16(logits(), rounding).view(1, -1), None),
                            act_fn=lambda y: swiglu(y, rounding), down_proj=lambda t: (down(t), None), expert_gate=None)
    expected = forward()(layer, x[None, :])
    activation = swiglu(round_bf16(logits(), rounding), rounding)
    actual = down(projected[None, :])
    assert actual.shape == (1, HIDDEN)
    report = dict(rounding=rounding, vllm=VLLM, reference_sha256=digest(expected),
                  activation_sha256=digest(projected), output_sha256=digest(actual),
                  affected_by_rounding=int((round_bf16(logits(), "rne") != round_bf16(logits(), "truncate")).sum()))
    for name, a, b in (("activation", projected, activation), ("down", actual, expected)):
        error = a.float() - b.float()
        relative_l2 = (error.norm() / b.float().norm()).item()
        report[name] = dict(mismatched=int((a != b).sum()), max_abs=error.abs().max().item(), rel_l2=relative_l2)
        assert a.isfinite().all() and relative_l2 <= 0.001, report
    assert report["affected_by_rounding"] > 0
    return report

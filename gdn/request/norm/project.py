"""Qwen single-card GDN output consumer, with synthetic QKVZ and projection weights."""
import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
from types import SimpleNamespace

from einops import rearrange
import torch
from torch.nn import functional as F

ASCEND = "5275f4bf77327d27259ec55a613039cce1b95772"
GDN = "vllm_ascend/attention/gdn.py"
PIN = "1eb17a21e46ed74c1dbbd54f5444b3a25131d79deb204b6cb4693e8a680c5caf"
HERE = Path(__file__).resolve().parent
EPS = 1.e-6


@lru_cache(maxsize=1)
def entry():
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3",
                                    f"https://raw.githubusercontent.com/vllm-project/vllm-ascend/{ASCEND}/{GDN}"])
    assert hashlib.sha256(data).hexdigest() == PIN
    tree = ast.parse(data)
    by_line = {n.lineno: n for n in ast.walk(tree) if isinstance(n, ast.stmt)}
    fn, = ast.parse("""
def execute(self, recurrent_out, z, core_attn_out, num_actual_tokens):
    input_is_scatter_ordered = use_combined_scatter = False
    pcp_group = None
    return out
""").body
    parts = [by_line[i] for i in (1422, 731, 736, 737)]
    assert [p.end_lineno for p in parts] == [1426, 735, 736, 749]
    fn.body[-1:-1] = parts
    env = dict(rearrange=rearrange)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), GDN, "exec"), env)
    return env["execute"]


def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@lru_cache(maxsize=1)
def weights():
    gen = torch.Generator().manual_seed(174)
    scale = (torch.randint(80, 176, (128,), generator=gen) / 128).bfloat16()
    proj = (torch.randint(-15, 16, (2560, 4096), generator=gen, dtype=torch.int16).float() / 512).bfloat16()
    return scale, proj


def packed_gate(offset, n):
    packed = torch.full((n, 12288), torch.nan, dtype=torch.bfloat16)
    pos = torch.arange(offset * 4096, (offset + n) * 4096).view(n, 4096)
    packed[:, 8192:] = ((pos * 73 % 257 - 128) / 64).bfloat16()
    z = packed[:, 8192:].reshape(n, 32, 128)
    assert z.storage_offset() == 8192 and z.stride()[-2:] == (128, 1)
    assert n == 1 or z.stride(0) == 12288
    return packed, z


def linear(t):
    assert t.shape[1] == 4096 and t.is_contiguous() and t.dtype == torch.bfloat16
    return F.linear(t, weights()[1])


def close(a, b):
    assert a.isfinite().all() and b.isfinite().all() and a.shape == b.shape
    x, y = a.float().flatten(1), b.float().flatten(1)
    delta = x - y
    rel = delta.norm(dim=1) / y.norm(dim=1)
    assert rel.max() <= 0.01, rel
    return dict(max_relative_l2=rel.max().item(), max_abs=delta.abs().max().item(),
                differing=int((a.view(torch.int16) != b.view(torch.int16)).sum()))


def consume(x, offset, norm, rounding):
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    n = len(x)
    packed, z = packed_gate(offset, n)
    w, _ = weights()
    before = [digest(t) for t in (x, packed, w)]
    owner = torch.full((n + 2, 32, 128), -111., dtype=x.dtype)
    buffer = owner[1:]
    buffer[:n].fill_(torch.nan)
    called = []

    def out_proj(rows):
        assert rows.data_ptr() == buffer.data_ptr() and rows.shape == (n, 4096)
        called.append(True)
        return linear(rows), None

    layer = SimpleNamespace(norm=norm, out_proj=out_proj, num_v_heads=32, tp_size=1, head_v_dim=128)
    # Give the upstream projection exactly the live rows. The backing allocation
    # has an extra row on either side to detect any padded or negative write.
    y = buffer[:n]
    result = entry()(layer, x, z, y, n)
    assert called == [True] and result.shape == (n, 2560)
    assert (owner[0] == -111.).all() and (owner[-1] == -111.).all()
    assert before == [digest(t) for t in (x, packed, w)]
    rstd = 1 / torch.sqrt(x.float().square().mean(-1, keepdim=True) + EPS)
    value = (x.float() * rstd * w.float()) * (z.float() * z.float().sigmoid())
    if rounding == "truncate":
        ref = (value.contiguous().view(torch.int32) >> 16).short().view(torch.bfloat16)
    else:
        assert rounding == "rne"
        ref = value.bfloat16()
    record = dict(offset=offset, tokens=n, x=before[0], gate=digest(z), z_stride=list(z.stride()),
                  norm=digest(y), projected=digest(result), selected=int(result[-1].argmax()),
                  rounding=rounding, norm_error=close(y, ref),
                  projection_error=close(result, linear(ref.view(n, 4096))))
    return result, record

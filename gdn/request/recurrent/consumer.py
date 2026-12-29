# SPDX-License-Identifier: Apache-2.0
"""Execute the pinned vLLM recurrent kernel under the CPU interpreter."""
from collections import Counter
from functools import cache
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

os.environ.setdefault("TRITON_INTERPRET", "1")
import triton
import triton.language as tl

REV = "82b186332050086d6d5abc711168eef352d83d9a"
FILE = "vllm/third_party/flash_linear_attention/ops/fused_recurrent.py"
ORIGINAL = "0e9da0158383f5c15526e42e752e9b1f2d1c7e3a0d06cfd73bfa070936d1a9e2"
CANDIDATE = "cbf3f2bd4bf6050530e1871c3ee48d8c455931f333c050141d15cf5667150378"
PAGE = (32, 128, 128)
SCALE = 128 ** -0.5


@cache
def _upstream():
    url = f"https://raw.githubusercontent.com/vllm-project/vllm/{REV}/{FILE}"
    src = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
    if hashlib.sha256(src).hexdigest() != ORIGINAL:
        raise ValueError("unexpected upstream fused_recurrent.py")
    return src


def source(root: Path, optimized: bool):
    work = root / ("recurrent_final" if optimized else "recurrent_original")
    path = work / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_upstream())
    if optimized:
        delta = Path(__file__).resolve().with_name("final.patch")
        subprocess.run(["git", "apply", delta], cwd=work, check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != CANDIDATE:
            raise ValueError("unexpected patched fused_recurrent.py")
    return path


def module(root: Path, optimized: bool):
    if os.environ.get("FLA_USE_FAST_OPS", "0") != "0":
        raise ValueError("only the default FLA math functions are supported")
    path = source(root, optimized)
    pkg = "_recurrent_final" if optimized else "_recurrent_original"
    package = ModuleType(pkg)
    package.__path__ = []
    # op.py binds these aliases before the CPU interpreter patches tl at launch.
    # Resolve the same language operations at call time in interpreter mode.
    ops = SimpleNamespace(exp=tl.exp, log=tl.log)
    if os.environ.get("TRITON_INTERPRET") == "1":
        ops = SimpleNamespace(exp=lambda x: tl.exp(x), log=lambda x: tl.log(x))
    spec = importlib.util.spec_from_file_location(pkg + ".fused_recurrent", path)
    mod = importlib.util.module_from_spec(spec)
    imports = {
        "vllm.platforms": SimpleNamespace(current_platform=None),
        "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton),
        pkg: package, pkg + ".op": ops, spec.name: mod,
    }
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(mod)
    return mod


def _projections(offset, n):
    t = torch.arange(offset * 4096, (offset + n) * 4096).view(n, 32, 128)
    k = ((t * 7) % 127 - 63).bfloat16()
    v = (((t * 23) % 83 - 41) / 64).bfloat16()
    return torch.roll(k, 3, -1), k, v


def _reference(q, k, v, g, beta, state):
    def unit(x):
        x = x.double()
        return x / (x.square().sum(dim=-1, keepdim=True) + 1e-6).sqrt()

    q, k = unit(q) * SCALE, unit(k)
    outputs = []
    for i in range(len(g)):
        state = state * g[i].double().exp()[:, None, None]
        key = k[i].unsqueeze(-1)
        residual = v[i].double() - (state @ key).squeeze(-1)
        update = beta[i].double()[:, None] * residual
        state = state + update.unsqueeze(-1) * key.transpose(1, 2)
        outputs.append((state @ q[i].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs), state


def _error(actual, expected, limit):
    # One norm per token or per state page. Never hide a bad token in a batch mean.
    assert actual.shape == expected.shape and expected.dtype == torch.float64
    diff = actual.double() - expected

    def norm(x):
        return torch.linalg.vector_norm(x.flatten(1), dim=1)

    relative = norm(diff) / norm(expected).clamp_min(torch.finfo(torch.float64).tiny)
    assert torch.isfinite(relative).all() and relative.max() <= limit, (relative, limit)
    return dict(max_abs=diff.abs().max().item(), relative_l2=relative.max().item(),
                relative_limit=limit, worst_index=relative.argmax().item())


def _accesses(tile, head, n, slot, final_only, stride):
    # Expected element offsets in the actual launch arguments, including padding.
    start = (head * 128 + tile * 32) * 128
    if slot:
        yield "ssm_state_indices", 0, 1
    yield "h0", slot * stride + start, 4096
    for t in range(n):
        head_row = t * 32 + head
        yield "q", head_row * 128, 128
        yield "k", head_row * 128, 128
        yield "v", head_row * 128 + tile * 32, 32
        yield "g", head_row, 1
        yield "beta", head_row, 1
        yield "o", head_row * 128 + tile * 32, 32
        if slot:
            yield "ssm_state_indices", 0, 1
            yield "ht", slot * stride + start, 4096
        elif not final_only:
            yield "ht", t * stride + start, 4096
    if final_only:
        yield "ht", start, 4096


def _launch(mod, q, k, v, g, beta, h0, slot, final_only):
    from triton.runtime.interpreter import InterpretedFunction, interpreter_builder as builder

    kernel = mod.fused_recurrent_gated_delta_rule_fwd_kernel.fn
    assert isinstance(kernel, InterpretedFunction)
    n = len(g)
    indices = torch.tensor([slot], dtype=torch.int32) if slot else None
    counts, tensors, pending = Counter(), {}, {}
    pages = 1 if final_only else n

    def before(**kw):
        assert not pending and kw["INPLACE_FINAL_STATE"] == bool(slot)
        assert kw.get("FINAL_ONLY", False) == final_only and kw["USE_INITIAL_STATE"]
        assert kw["IS_CONTINUOUS_BATCHING"] == bool(slot) and not kw["IS_SPEC_DECODING"]
        assert kw["h0"].data_ptr() == h0.data_ptr() and kw["h0"].stride() == h0.stride()
        assert kw["o"].shape == (1, 1, n, 32, 128) and kw["o"].is_contiguous()
        out = kw["ht"]
        if slot:
            assert out.data_ptr() == h0.data_ptr() and out.stride() == h0.stride()
        else:
            assert out.shape == (pages, *PAGE) and out.is_contiguous()
            assert out.data_ptr() != h0.data_ptr()
        assert out.dtype == torch.float32 and kw["o"].dtype == torch.bfloat16
        tensors.update(kw)
        for tile in range(4):
            for head in range(32):
                pending[0, tile, head] = _accesses(tile, head, n, slot, final_only, h0.stride(0))

    def check(ptrs, mask, write):
        program = builder.grid_idx
        name, offset, length = next(pending[program])
        assert write == (name in ("o", "ht")), (program, name)
        tensor = tensors[name]
        width = tensor.element_size()
        valid = ptrs.data.ravel()[mask.data.ravel().astype(bool)]
        first = tensor.data_ptr() + offset * width
        assert valid.size == length and int(valid[0]) == first, (program, name, offset)
        if length > 1:
            assert np.all(np.diff(valid) == width), (program, name)
        counts[name] += length * width

    load, store = builder.create_masked_load, builder.create_masked_store

    def read(ptrs, mask, *args, **kw):
        check(ptrs, mask, False)
        return load(ptrs, mask, *args, **kw)

    def write(ptrs, value, mask, *args, **kw):
        check(ptrs, mask, True)
        return store(ptrs, value, mask, *args, **kw)

    extra = {"final_only": True} if final_only else {}
    with (patch.object(kernel, "pre_run_hooks", [before]),
          patch.object(builder, "create_masked_load", read),
          patch.object(builder, "create_masked_store", write)):
        output, states = mod.fused_recurrent_gated_delta_rule_fwd(
            q[None], k[None], v[None], g[None], beta[None], SCALE, h0,
            inplace_final_state=bool(slot), ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True, **extra)
    assert builder.grid_dim == (1, 4, 32) and len(pending) == 128
    assert all(next(it, None) is None for it in pending.values())
    assert output.data_ptr() == tensors["o"].data_ptr() and states.data_ptr() == tensors["ht"].data_ptr()
    assert counts["ht"] == pages * counts["h0"] == pages * h0[0].nbytes
    assert counts["o"] == output.nbytes == n * 32 * 128 * 2
    traffic = dict(programs=len(pending), state_read_bytes=counts["h0"],
                   state_write_bytes=counts["ht"], readout_write_bytes=counts["o"],
                   state_allocation_bytes=0 if slot else states.nbytes,
                   index_read_bytes=counts["ssm_state_indices"])
    return output[0], states[slot if slot else -1], traffic


class Engine:
    """One request, one fixed physical state slot, sixteen ordered batches."""

    def __init__(self, tmp_root: Path, optimized: bool):
        if not __debug__ or os.environ.get("TRITON_INTERPRET") != "1":
            raise RuntimeError("Engine requires assertions and TRITON_INTERPRET=1")
        self.mod = module(tmp_root, optimized)
        self.optimized = optimized
        self.steps = []
        self.reference = self.last = self.page = None
        self.offset = 0

    def step(self, g, beta, initial, offset, cache, slot):
        n = 1 if offset else 64
        assert offset == self.offset and 0 <= offset < 79
        assert g.shape == beta.shape == (n, 32)
        assert g.dtype == torch.float32 and beta.dtype == torch.bfloat16
        assert g.is_contiguous() and beta.is_contiguous()
        assert initial.shape == PAGE and initial.is_contiguous() and initial.dtype == torch.float32
        assert cache.ndim == 4 and cache.shape[1:] == PAGE and cache.dtype == torch.float32
        assert 0 < slot < len(cache) and cache[slot].is_contiguous()
        assert cache.stride(0) >= initial.numel()
        assert all(t.device.type == "cpu" and not t.requires_grad for t in (g, beta, initial, cache))
        page = (cache.data_ptr(), cache.stride(), slot)
        if not offset:
            self.page = page
            self.reference = initial.double()
            h0 = initial.unsqueeze(0)
        else:
            assert page == self.page and initial.data_ptr() == cache[slot].data_ptr()
            assert torch.equal(initial, self.last)
            h0 = cache
        q, k, v = _projections(offset, n)
        expected, self.reference = _reference(q, k, v, g, beta, self.reference)
        only = self.optimized and not offset
        readout, final, traffic = _launch(
            self.mod, q, k, v, g, beta, h0, slot if offset else 0, only)
        if offset:
            assert final.data_ptr() == cache[slot].data_ptr()
        self.offset += n
        # Scale the FP32 comparison by both dot-product widths and chain length.
        # This is a screening threshold, not a forward-error bound.
        state_limit = (2 * PAGE[-1] + 16) * self.offset * torch.finfo(torch.float32).eps
        readout_limit = 2 * torch.finfo(torch.bfloat16).eps
        state_error = _error(final[None], self.reference[None], state_limit)
        readout_error = _error(readout, expected, readout_limit)
        self.steps.append(dict(offset=offset, tokens=n, final_only=only, slot=slot,
                               readout_error=readout_error, state_error=state_error, **traffic))
        self.last = final.clone()
        return readout, final

    def report(self):
        assert self.offset == 79 and len(self.steps) == 16
        return dict(vllm=REV, source=FILE, upstream_sha256=ORIGINAL,
                    source_sha256=CANDIDATE if self.optimized else ORIGINAL,
                    triton=triton.__version__, optimized=self.optimized, scale=SCALE,
                    prefill_state_write_bytes=self.steps[0]["state_write_bytes"],
                    decode_state_write_bytes=sum(s["state_write_bytes"] for s in self.steps[1:]),
                    max_readout_relative_l2=max(s["readout_error"]["relative_l2"] for s in self.steps),
                    max_state_relative_l2=max(s["state_error"]["relative_l2"] for s in self.steps),
                    steps=self.steps)

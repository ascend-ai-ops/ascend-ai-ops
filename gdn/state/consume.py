"""Run both real state-index grids and consume their output across a cache boundary."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch
from triton.runtime.interpreter import InterpretedFunction, interpreter_builder

from state_source import HERE, SPEC, modules

GDN = HERE.parent
sys.path.insert(0, str(GDN / "ascendc"))
from replay import advance, build, data, digest, gate_reference

SHAPE = (32, 128, 128)
ARCH = platform.machine()


def transfer(mod, cache, ids, *, flags=None, source=None, dtype=None, block):
    """Check each live address against the physical tensor *before* native interpreter access."""
    gather = flags is not None
    assert gather == (source is None)
    kernel = mod._gather_ssm_states_kernel if gather else mod._scatter_ssm_states_kernel
    assert isinstance(kernel, InterpretedFunction)
    builder = interpreter_builder
    load, store = builder.create_masked_load, builder.create_masked_store
    width = cache[0].numel()
    counts = dict(flags=0, ids=0, cache=0, dense=0)
    seen = set()
    grid = (math.ceil(width / block), len(ids))
    pending = {}

    def before(*args, **kw):
        nonlocal dense
        dense = args[3 if gather else 2]
        assert kw["BLOCK_SIZE"] == block
        for i, slot in enumerate(ids.tolist()):
            for tile in range(grid[0]):
                reads = []
                if gather:
                    reads.append(("flags", flags, i, 0, 1))
                start = tile * block
                length = min(width - start, block)
                page = ("cache", cache, slot, start, length)
                row = ("dense", dense, i, start, length)
                if not gather or flags[i].item():
                    reads.extend([("ids", ids, i, 0, 1), page if gather else row])
                pending[(tile, i, 0)] = (reads, row if gather else page)

    def check(ptrs, mask, write):
        valid = ptrs.data.ravel()[mask.data.astype(bool).ravel()]
        if not valid.size:
            return
        key = builder.grid_idx
        reads, output = pending[key]
        if write:
            assert not reads and key not in seen
            seen.add(key)
            access = output
        else:
            assert key not in seen and reads, ("unexpected read", key)
            access = reads.pop(0)
        name, tensor, i, start, size = access
        step = tensor.element_size()
        first = tensor.data_ptr() + (i * tensor.stride(0) + start) * step
        assert valid.size == size and int(valid[0]) == first, (name, key, valid.size, size)
        if size > 1:
            assert np.all(np.diff(valid) == step)
        counts[name] += size

    def read(ptrs, mask, *args, **kwargs):
        check(ptrs, mask, False)
        return load(ptrs, mask, *args, **kwargs)

    def write(ptrs, value, mask, *args, **kwargs):
        check(ptrs, mask, True)
        return store(ptrs, value, mask, *args, **kwargs)

    dense = None
    with (patch.object(kernel, "pre_run_hooks", [before]),
          patch.object(builder, "create_masked_load", read),
          patch.object(builder, "create_masked_store", write)):
        if gather:
            out = mod.gather_ssm_states(cache, ids, flags, output_dtype=dtype)
        else:
            out = mod.scatter_ssm_states_(cache, ids, source)
    assert builder.grid_dim == (*grid, 1) and len(seen) == len(pending) == math.prod(grid)
    return out, dict(grid=grid, elements=counts, block=block, programs=len(seen))


def pages(shape, n=4, pad=13):
    width = math.prod(shape)
    full = torch.full((n, width + pad), -91., dtype=torch.float32)
    view = full[:, :width].view(n, *shape)
    # Exactly representable in both FP32 and BF16. Padding is deliberately unaligned.
    view.copy_(((torch.arange(n * width).view_as(view) * 17 % 127) - 63) / 128.)
    return full, view


def run_gate(call, n, step):
    args = data(n, step)
    gate = torch.full((n, 32), torch.nan)
    beta = torch.full((n, 32), torch.nan, dtype=torch.bfloat16)
    metrics = (ct.c_uint64 * 4)()
    assert call(*(t.data_ptr() for t in (*args, gate, beta)), n, metrics) == 0
    ref = gate_reference(args)
    assert torch.equal(beta, ref[1])
    torch.testing.assert_close(gate.double(), ref[0], atol=3e-6, rtol=3e-6)
    return (gate, beta), ref


def sequence(mod, block, gates):
    storage, cache = pages(SHAPE)
    expected = storage.clone()
    ref = expected[:, :math.prod(SHAPE)].view_as(cache)
    ids = torch.tensor([9, 3, 9, 0], dtype=torch.int32)[1::2]
    flags = torch.tensor([False, True, False, False])[1::2]
    history = []
    for step in range(2):
        lengths = (64, 17) if not step else (1, 1)
        if step:
            flags.fill_(True)
        init, gather = transfer(mod, cache, ids, flags=flags, block=block)
        assert torch.equal(init, torch.stack([cache[slot] if flags[i] else torch.zeros_like(cache[slot])
                                              for i, slot in enumerate(ids.tolist())]))
        _, result = pages(SHAPE, n=2, pad=7)
        outputs = []
        errors = []
        for i, n in enumerate(lengths):
            slot = ids[i].item()
            offset = (64, 17)[i] if step else 0
            gate, golden = gates[step, n]
            initial = ref[slot].double() if flags[i] else torch.zeros_like(ref[slot], dtype=torch.float64)
            truth, final = advance(*golden, initial, offset)
            out, state = advance(*gate, init[i].double(), offset)
            result[i].copy_(state)
            ref[slot].copy_(final)
            torch.testing.assert_close(out, truth, rtol=3e-6, atol=3e-6)
            errors.append((out - truth).abs().max().item())
            outputs.append(out)
        old = storage.clone()
        _, scatter = transfer(mod, cache, ids, source=result, block=block)
        old[ids.long(), :math.prod(SHAPE)] = result.flatten(1)
        assert torch.equal(storage, old)
        torch.testing.assert_close(storage, expected, rtol=3e-6, atol=3e-6)
        history.append(dict(lengths=lengths, gather=gather, scatter=scatter,
                            readout_sha256=digest(*outputs), physical_sha256=digest(storage),
                            max_readout_error=max(errors), max_page_error=(storage - expected).abs().max().item()))
    return history


def check_io(mod, block, shape):
    full, cache = pages(shape)
    ids = torch.tensor([3, 2, 0, 1], dtype=torch.int64)[::2]
    flags = torch.tensor([True, False, False, True])[::2]
    before = full.clone()
    dst, reads = transfer(mod, cache, ids, flags=flags, dtype=torch.bfloat16, block=block)
    assert torch.equal(dst[0], cache[3].bfloat16()) and dst[1].count_nonzero() == 0
    assert torch.equal(before, full)
    _, writes = transfer(mod, cache, ids, source=dst, block=block)
    before[0, :math.prod(shape)].zero_()
    assert torch.equal(before, full)
    return dict(gather=reads, scatter=writes, digest=digest(full, dst))


def main(root, output):
    torch.set_num_threads(1)
    report = dict(rev=SPEC["rev"], arch=ARCH, variants={})
    item = json.loads((GDN / "evidence" / ARCH / "ascendc.json").read_text())["live"]
    report["tilelang_source_sha256"] = item["sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        call = build(GDN / "bridge" / ARCH, Path(tmp), "live", item)
        gates = {(step, n): run_gate(call, n, step) for step, n in [(0, 64), (0, 17), (1, 1)]}
        for label, mod in modules(root).items():
            block = 8192 if label == "candidate" else 1024
            report["variants"][label] = dict(sequence=sequence(mod, block, gates),
                                             cast=check_io(mod, block, SHAPE),
                                             tail=check_io(mod, 1024, (1025,)))
            print(label, report["variants"][label], flush=True)
    a, b = report["variants"].values()
    assert a["tail"] == b["tail"] and a["cast"]["digest"] == b["cast"]["digest"]
    for x, y in zip(a["sequence"], b["sequence"], strict=True):
        assert x["physical_sha256"] == y["physical_sha256"] and x["readout_sha256"] == y["readout_sha256"]
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))

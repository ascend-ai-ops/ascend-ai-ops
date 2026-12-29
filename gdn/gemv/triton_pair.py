"""Contiguous single-token BF16 projection. CPU interpreter or offline A2 lowering only."""
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
from unittest.mock import patch

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("interpret", "lower") or not __debug__:
        raise SystemExit("python triton_pair.py {interpret,lower} results")
    # Triton selects the interpreter while decorating the kernels.
    os.environ["TRITON_INTERPRET"] = "1" if sys.argv[1] == "interpret" else "0"

import numpy as np
import torch
import triton
import triton.language as tl

from fixture import consume, projections

MID, WIDTH, ROWS, COLS = 9216, 2560, 64, 128


@triton.jit
def project(X, W, Y, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            PAIR: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    gate = tl.full((BN,), 0.0, tl.float32)
    up = tl.full((BN,), 0.0, tl.float32)
    for block in range(0, K // BK):
        cols = block * BK + tl.arange(0, BK)
        xx = tl.load(X + cols).to(tl.float32)
        offsets = rows[:, None] * K + cols[None, :]
        wg = tl.load(W + offsets).to(tl.float32)
        gate += tl.sum(wg * xx[None, :], axis=1)
        if PAIR:
            wu = tl.load(W + N * K + offsets).to(tl.float32)
            up += tl.sum(wu * xx[None, :], axis=1)
    gate_bf = gate.to(tl.bfloat16)
    if PAIR:
        up_bf = up.to(tl.bfloat16)
        g = gate_bf.to(tl.float32)
        u = up_bf.to(tl.float32)
        result = (g / (1.0 + tl.exp(-g))) * u
        tl.store(Y + rows, result.to(tl.bfloat16))
    else:
        tl.store(Y + rows, gate_bf)


@triton.jit
def activate(Packed, Y, N: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    g = tl.load(Packed + rows).to(tl.float32)
    u = tl.load(Packed + N + rows).to(tl.float32)
    result = (g / (1.0 + tl.exp(-g))) * u
    tl.store(Y + rows, result.to(tl.bfloat16))


def launches(x, w):
    assert x.shape == (WIDTH,) and w.shape == (2 * MID, WIDTH)
    assert MID % ROWS == WIDTH % COLS == 0
    assert all(t.is_contiguous() and t.dtype == torch.bfloat16 and t.device.type == "cpu"
               for t in (x, w))
    packed = x.new_full((2 * MID,), torch.nan)
    y = x.new_full((MID,), torch.nan)
    paired = torch.full_like(y, torch.nan)
    params = dict(N=MID, BN=ROWS, num_warps=8, enable_fp_fusion=False)
    yield "project", project, (2 * MID // ROWS,), (x, w, packed), dict(params, K=WIDTH, BK=COLS, PAIR=False)
    yield "activate", activate, (MID // ROWS,), (packed, y), params
    yield "paired", project, (MID // ROWS,), (x, w, paired), dict(params, K=WIDTH, BK=COLS, PAIR=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def trace(label, fn, grid, args, kwargs):
    """Check actual interpreter addresses before every native load and store."""
    from triton.runtime.interpreter import InterpretedFunction, interpreter_builder as builder
    assert isinstance(fn, InterpretedFunction)
    load, store, trunc = builder.create_masked_load, builder.create_masked_store, builder.create_fp_trunc
    # A step names one complete, ordered load tile. The exact expected affine
    # span per (program, step) proves coverage without a 90 MiB address bitmap.
    reads, casts = Counter(), Counter()
    completed = set()
    counts = Counter()
    host = []
    paired = label == "paired"
    act = label == "activate"
    per_k = 3 if paired else 2
    steps = 2 if act else WIDTH // COLS * per_k
    lanes = np.arange(ROWS, dtype=np.uint64) * 2
    columns = np.arange(COLS, dtype=np.uint64) * 2
    weights = (lanes[:, None] * WIDTH + columns[None, :]).ravel()
    # Capture the real narrowing operands and results, including both internal
    # values in the fused kernel, without inserting extra GM stores.
    precast = np.empty(2 * MID, dtype=np.float32)
    bits = np.empty(2 * MID, dtype=np.uint16)

    def before(*tensors, **kw):
        host.extend(tensors)
        assert len(host) == len(args) and kw["N"] == MID and kw["BN"] == ROWS

    def program():
        p, y, z = builder.grid_idx
        assert y == z == 0 and 0 <= p < grid[0] and p not in completed
        return p

    def check(ptrs, mask, name, tensor, start, relative):
        base = np.uint64(tensor.data_ptr() + start * 2)
        assert mask.data.all() and ptrs.data.size == relative.size
        assert np.array_equal(ptrs.data.ravel(), base + relative), (label, name, builder.grid_idx)
        counts[name] += int(ptrs.data.size) * 2

    def read(ptrs, mask, *rest, **kw):
        p = program()
        step = reads[p]
        assert step < steps
        if act:
            check(ptrs, mask, "packed_read", host[0], p * ROWS + step * MID, lanes)
        else:
            block, part = divmod(step, per_k)
            col = block * COLS
            if part == 0:
                check(ptrs, mask, "x_read", host[0], col, columns)
            else:
                row = p * ROWS + (part - 1) * MID
                check(ptrs, mask, "w_read", host[1], row * WIDTH + col, weights)
        reads[p] += 1
        return load(ptrs, mask, *rest, **kw)

    def narrow(src, dst):
        p = program()
        out = trunc(src, dst)
        assert reads[p] == steps and dst.scalar == tl.bfloat16 and src.data.dtype == np.float32
        values = src.data.ravel()
        raw = out.data.ravel().view(np.uint16)
        # InterpreterBuilder.cast_impl passes rounding_mode=None in 3.6.0.
        # Observe that choice. No emulation or replacement of its result.
        assert values.size == ROWS and np.array_equal(raw, values.view(np.uint32) >> 16)
        if not act and casts[p] < (2 if paired else 1):
            start = p * ROWS + casts[p] * MID
            precast[start:start + ROWS] = values
            bits[start:start + ROWS] = raw
        casts[p] += 1
        return out

    def write(ptrs, value, mask, *rest, **kw):
        p = program()
        assert reads[p] == steps and casts[p] == (3 if paired else 1)
        target = "packed_write" if label == "project" else "output_write"
        check(ptrs, mask, target, host[-1], p * ROWS, lanes)
        completed.add(p)
        return store(ptrs, value, mask, *rest, **kw)

    with (patch.object(fn, "pre_run_hooks", [before]), patch.object(builder, "create_masked_load", read),
          patch.object(builder, "create_masked_store", write), patch.object(builder, "create_fp_trunc", narrow)):
        fn[grid](*args, **kwargs)
    assert builder.grid_dim == (*grid, 1, 1) and len(completed) == grid[0]
    assert args[-1].isfinite().all()
    item = dict(grid=grid, bytes=dict(counts), total_bytes=sum(counts.values()),
                loads=sum(reads.values()), stores=len(completed), bf16_cast_values=sum(casts.values()) * ROWS,
                output_sha256=sha(args[-1].view(torch.uint8).numpy().tobytes()))
    if not act:
        assert counts["w_read"] == 2 * MID * WIDTH * 2 and counts["x_read"] == grid[0] * WIDTH * 2
        assert np.isfinite(precast).all()
        item.update(fp32_sha256=sha(precast.tobytes()), projection_bf16_sha256=sha(bits.tobytes()),
                    differs_from_rne=int(np.count_nonzero(bits != torch.from_numpy(precast).bfloat16()
                                                          .view(torch.uint16).numpy())))
        assert item["differs_from_rne"] > 0
    return item


def interpret():
    assert importlib.metadata.version("triton") == "3.6.0"
    items = {}
    for name, fn, grid, args, kwargs in launches(*projections()):
        item = items[name] = trace(name, fn, grid, args, kwargs)
        if name != "project":
            item["consumer"] = consume(args[-1], rounding="truncate")
        print(name, item, flush=True)
    a, b, pair = items["project"], items["activate"], items["paired"]
    assert a["fp32_sha256"] == pair["fp32_sha256"]
    assert a["output_sha256"] == a["projection_bf16_sha256"] == pair["projection_bf16_sha256"]
    assert b["output_sha256"] == pair["output_sha256"] and b["consumer"] == pair["consumer"]
    assert a["bytes"]["packed_write"] == b["bytes"]["packed_read"] == 4 * MID
    return dict(variants=items, observed_rounding="truncate", timing=False,
                separate_bytes=a["total_bytes"] + b["total_bytes"], paired_bytes=pair["total_bytes"])


def conversions(code):
    # Track the *same* SSA values through narrowing and re-expansion.
    names = re.findall(r"(%[\w.$-]+) = arith\.truncf [^\n]*?: tensor<64xf32> to tensor<64xbf16>", code)
    widen = re.findall(r"arith\.extf (%[\w.$-]+) : tensor<64xbf16> to tensor<64xf32>", code)
    return dict(narrow=len(names), widen=len(widen), round_trips=sorted(set(names) & set(widen)))


def adapter_stats(code, label):
    # WorkspaceArgIdx is a standard ABI argument, even for kernels with no
    # workspace users. Distinguish uses from the declaration and local tiles.
    header, = [line for line in code.splitlines() if "func.func @" in line]
    args = re.findall(r"(%arg\d+): memref<\?xbf16>", header)
    keys = ["packed", "output"] if label == "activate" else ["x", "w", "output"]
    assert len(args) == len(keys)
    origins = dict(zip(args, keys))
    slot = re.search(r"WorkspaceArgIdx = (\d+)", header)
    workspace = []
    copies = Counter()
    allocs = []
    gm_views = []
    for line in code.splitlines():
        if line == header:
            continue
        if slot and re.search(r"%arg" + slot.group(1) + r"\b", line):
            workspace.append(line.strip())
        alias = re.search(r"(%\w+) = memref\.(?:reinterpret_cast|subview|cast) (%\w+)", line)
        if alias and alias[2] in origins:
            origins[alias[1]] = origins[alias[2]]
            if "reinterpret_cast" in line:
                gm_views.append(line.strip())
        src = re.search(r"(?:memref\.copy|memref\.load|bufferization\.to_tensor) (%\w+)", line)
        if src and src[1] in origins:
            copies[origins[src[1]]] += 1
        if "memref.alloc" in line:
            allocs.append(line.strip())
    return dict(workspace_arg=int(slot[1]) if slot else None, workspace_uses=workspace,
                gm_read_sites=dict(copies), gm_views=gm_views, local_alloc_sites=allocs,
                output_sites=code.count("bufferization.materialize_in_destination"),
                tensor_empty_sites=code.count("tensor.empty"), loops=code.count("scf.for"),
                transposes=code.count("linalg.transpose"), rounding=conversions(code))


def lower_one(folder, label, fn, grid, args, kwargs):
    from triton._C.libtriton import ir
    from triton.backends.ascend.compiler import AscendBackend
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    bound, specs, opts = bind(*args, **kwargs)
    options, signature, constants, attrs = fn._pack_args(backend, kwargs, bound, specs, opts)
    assert not options.enable_fp_fusion
    source = ASTSource(fn, signature, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, source.language)
    mod = source.make_ir(target, options, backend.get_codegen_implementation(options),
                         backend.get_module_map(), ctx)
    meta = dict(target=target, **vars(options))
    mod = stages["ttir"](mod, meta)
    ttir = str(mod)
    (folder / (label + ".ttir")).write_text(ttir)
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        adapter = stages["ttadapter"](mod, meta)
    (folder / (label + ".mlir")).write_text(adapter)
    assert target.arch in ttir and "tt.store" in ttir and target.arch in adapter
    assert "tt.load" not in adapter and "tt.store" not in adapter
    loads = [line.strip() for line in ttir.splitlines() if " = tt.load " in line]
    stats = adapter_stats(adapter, label)
    reasons = []
    expected = {"project": {"x": 1, "w": 1}, "activate": {"packed": 2}, "paired": {"x": 1, "w": 2}}[label]
    if stats["gm_read_sites"] != expected or len(loads) != sum(expected.values()):
        reasons.append("input read sites differ from the single traversal schedule")
    if sum("tensor<64x128x!tt.ptr<bf16>>" in line for line in loads) != expected.get("w", 0):
        reasons.append("unexpected TTIR weight tiles")
    if label != "activate" and (stats["loops"] != 1 or ttir.count("scf.for") != 1):
        reasons.append("K loop no longer identifiable as one pass")
    if stats["workspace_arg"] is None or stats["workspace_uses"] or meta.get("workspace_size"):
        reasons.append("cannot exclude explicit GM workspace")
    if stats["output_sites"] != 1 or stats["transposes"] or 'mix_mode = "aiv"' not in adapter:
        reasons.append("unexpected store, layout conversion or core mode")
    if re.search(r"fastmath<(?!none>)|math\.fma\b", ttir + adapter):
        reasons.append("fast math or FMA present")
    rounding = conversions(ttir)
    for stage, item in (("ttir", rounding), ("ttadapter", stats["rounding"])):
        if item["narrow"] != (3 if label == "paired" else 1) or (
                label == "paired" and len(item["round_trips"]) != 2):
            reasons.append(f"{stage} does not preserve the expected BF16 conversions")
    return dict(grid=grid, signature=signature, enable_fp_fusion=options.enable_fp_fusion,
                ttir_sha256=sha(ttir.encode()), adapter_sha256=sha(adapter.encode()),
                ttir_loads=loads, ttir_rounding=rounding, adapter=stats,
                workspace_bytes_reported=meta.get("workspace_size"), rejection_reasons=reasons)


def lower(output):
    version = importlib.metadata.version("triton-ascend")
    assert version == "3.6.0.post3"
    items, reasons = {}, []
    # Derive pointer signatures and specialization attributes from real tensors.
    # The host compiler never executes a device kernel.
    for label, fn, grid, args, kwargs in launches(*projections()):
        item = items[label] = lower_one(output, label, fn, grid, args, kwargs)
        reasons.extend(label + ": " + reason for reason in item["rejection_reasons"])
        print(label, item, flush=True)
    return dict(backend=version, target="Ascend910B2", assumed_cann_version="9.2.1",
                last_stage="ttadapter", device_compile=False, physical_workspace_verified=False,
                variants=items, rejection_reasons=reasons, static_checks_passed=not reasons)


if __name__ == "__main__":
    mode, directory = sys.argv[1:]
    folder = Path(directory).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    data = interpret() if mode == "interpret" else lower(folder)
    data.update(arch=platform.machine(), shape=[1, 2 * MID, WIDTH], tile=[ROWS, COLS],
                script_sha256=sha(Path(__file__).read_bytes()))
    (folder / (mode + ".json")).write_text(json.dumps(data, indent=2) + "\n")

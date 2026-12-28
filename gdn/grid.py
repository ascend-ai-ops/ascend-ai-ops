"""Run the pinned vLLM-Ascend wrapper and kernel through Triton's CPU interpreter."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction, interpreter_builder

from inputs import inputs


SOURCE = Path("vllm_ascend/ops/triton/fused_gdn_gating.py")
SHA256 = "d991ae9dba15a4b5176a42be70dad6033eff67cd30a072c01b0af406a54b264b"
PATCH = Path(__file__).resolve().with_name("ascend-grid.patch")
CORES = 48


def load(path):
    # Supply only the two imports that would otherwise require the NPU stack.
    imports = {
        "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton),
        "vllm_ascend.ops.triton.triton_utils": SimpleNamespace(get_vectorcore_num=lambda: CORES),
    }
    spec = importlib.util.spec_from_file_location("gating", path)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(mod)
    assert isinstance(mod.fused_gdn_gating_kernel, InterpretedFunction)
    return mod


def run(mod, args, raw, expected_beta):
    kernel = mod.fused_gdn_gating_kernel
    builder = interpreter_builder
    store = builder.create_masked_store
    truncate = builder.create_fp_trunc
    check_cast = not raw and args[2].dtype == torch.bfloat16
    cast_inputs = []
    beta_base = None
    pending = []
    stores = []
    active = set()

    def before(g, beta, *rest, **kwargs):
        nonlocal beta_base
        beta_base = beta.data_ptr()
        for out in (g, beta):
            out.fill_(float("nan"))
            base, step = out.data_ptr(), out.element_size()
            pending.append(set(range(base, base + step * out.numel(), step)))

    def observe_cast(src, dst):
        result = truncate(src, dst)
        # Triton 3.6.0 InterpreterBuilder.cast_impl passes rounding_mode=None
        # to _convert_float. Verify the bits on the actual FP32 sigmoid.
        assert check_cast and not cast_inputs and dst.scalar == tl.bfloat16
        cast_inputs.append(src.data)
        np.testing.assert_array_equal(result.data, src.data.view(np.uint32) >> 16)
        return result

    def observe(ptrs, value, mask, *options):
        # Each tile issues a g store followed by a beta store. Check the
        # actual unmasked addresses before forwarding to the native store.
        valid = mask.data.astype(bool)
        selected = ptrs.data[valid]
        remaining = pending[len(stores) % 2]
        for address in selected.flat:
            remaining.remove(int(address))  # rejects duplicate or out-of-range writes
        if check_cast and len(stores) % 2:
            indices = ((selected - beta_base) // 2).astype(np.intp)
            fp32 = cast_inputs.pop()[valid]
            np.testing.assert_allclose(fp32, expected_beta.numpy().ravel()[indices],
                                       rtol=2e-6, atol=2e-6)
            np.testing.assert_array_equal(value.data[valid], fp32.view(np.uint32) >> 16)
        if selected.size:
            active.add(builder.grid_idx)
        stores.append(mask.data.size)
        return store(ptrs, value, mask, *options)

    with (patch.object(kernel, "pre_run_hooks", [before]),
          patch.object(kernel, "run", wraps=kernel.run) as launch,
          patch.object(builder, "create_fp_trunc", observe_cast),
          patch.object(builder, "create_masked_store", observe)):
        out = mod.fused_gdn_gating_patch(*args, output_raw_beta=raw)
    launch.assert_called_once()
    assert len(pending) == 2 and not any(pending) and not cast_inputs
    kw = launch.call_args.kwargs
    programs, seq = kw["grid"]
    assert seq == 1 and builder.grid_dim == (programs, 1, 1)
    assert stores[::2] == stores[1::2]
    return out, dict(programs=programs, empty_programs=programs - len(active),
                     block_rows=kw["BLK_BATCHES"], block_heads=kw["BLK_HEADS"],
                     row_iter=kw["ROW_ITER"], tiles=len(stores) // 2, lanes=sum(stores[::2]))


def byte_string(x):
    # NumPy has no native bfloat16 array here. Keep the original storage bits.
    return x.detach().view(torch.uint8).numpy().tobytes()


def check(original, changed, rows, heads, raw, dtype="fp32"):
    args = inputs(rows, heads, phase=int(raw))
    if dtype == "bf16":
        w, a, b, d = args
        args = (torch.nn.Parameter(w, requires_grad=False), a.bfloat16(), b.bfloat16(),
                torch.nn.Parameter(d.bfloat16(), requires_grad=False))
    log_a, a, b, bias = (x.double() for x in args)
    g = -torch.exp(log_a) * torch.nn.functional.softplus(a + bias, threshold=20)
    reference = (g.unsqueeze(0), (b if raw else torch.sigmoid(b)).unsqueeze(0))
    old, baseline = run(original, args, raw, reference[1])
    new, candidate = run(changed, args, raw, reference[1])
    if rows <= 64 and heads == 32:
        assert candidate["programs"] == (rows + 7) // 8 and candidate["empty_programs"] == 0
        assert (candidate["block_rows"], candidate["block_heads"], candidate["row_iter"]) == (8, 32, 1)
    else:
        assert candidate == baseline
    bitwise_equal = all(byte_string(x) == byte_string(y) for x, y in zip(old, new))
    extra = {}
    if dtype == "bf16":
        assert bitwise_equal
        assert old[0].dtype == new[0].dtype == torch.float32
        assert old[1].dtype == new[1].dtype == torch.bfloat16
        # Keep the PyTorch BF16 comparison separate from the interpreter's
        # observed truncation and the FP64 mathematical reference.
        rounded = (args[2] if raw else torch.sigmoid(args[2])).unsqueeze(0)
        delta = (new[1].float() - rounded.float()).abs()
        ulps = (new[1].view(torch.int16).int() - rounded.view(torch.int16).int()).abs()
        assert ulps.max().item() <= (0 if raw else 1)
        extra = dict(beta_conversion="identity" if raw else "truncate_fp32",
                     beta_bf16_abs_max=delta.max().item(),
                     beta_bf16_mismatches=torch.count_nonzero(delta).item(),
                     beta_bf16_ulp_max=ulps.max().item())
    errors = []
    for left, right, expected in zip(old, new, reference):
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-6)
        if dtype == "fp32" or left.dtype == torch.float32 or raw:
            for result in (left, right):
                torch.testing.assert_close(result.double(), expected, rtol=2e-6, atol=2e-6)
        errors.append(max((v.double() - expected).abs().max().item() for v in (left, right)))
    if raw:
        assert torch.equal(new[1][0], args[2]) and torch.equal(old[1][0], args[2])
    return dict(rows=rows, heads=heads, dtype=dtype, raw=raw, baseline=baseline, candidate=candidate,
                input_sha256=hashlib.sha256(b"".join(map(byte_string, args))).hexdigest(),
                g_abs_max=errors[0], beta_abs_max=errors[1],
                bitwise_equal=bitwise_equal, **extra)


def main(root, output):
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    source = (root / SOURCE).read_bytes()
    assert hashlib.sha256(source).hexdigest() == SHA256
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / SOURCE
        target.parent.mkdir(parents=True)
        target.write_bytes(source)
        subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True)
        original, changed = load(root / SOURCE), load(target)
        # Main prefill, raw beta, partial tail, decode, then both fallback guards.
        cases = [check(original, changed, *case) for case in (
            (64, 32, False), (64, 32, True), (17, 32, False), (1, 32, True),
            (65, 32, False), (32, 31, False),
            (64, 32, False, "bf16"), (17, 32, True, "bf16"),
        )]
    report = dict(arch=platform.machine(), torch=torch.__version__, triton=triton.__version__,
                  numpy=np.__version__, source_sha256=SHA256, simulated_vector_cores=CORES,
                  patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(), cases=cases)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(cases[0]))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))

"""Projection views into a strided convolution and its single-row successor."""
import ast
import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import torch

import conv
import source

HERE = Path(__file__).resolve().parent
GDN = HERE.parents[1]
ARCH = platform.machine()
sys.path[:0] = [str(HERE.parent / "recurrent"), str(HERE.parent / "norm"), str(GDN / "ascendc")]
import consumer
from project import digest, entry, linear, weights, packed_gate
from replay import build, data, gate_reference


def splitters(root):
    path = root / "packed_original" / source.GDN
    tree = ast.parse(source._checked(path, source.ORIGINAL[source.GDN]))
    names = ("_split_head_first_conv_output", "_rearrange_decode_qkv")
    functions = [n for n in tree.body if getattr(n, "name", None) in names]
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return tuple(namespace[k] for k in names)


def normalizer(root):
    path = HERE.parent / "norm" / "source.py"
    spec = importlib.util.spec_from_file_location("gdn_norms", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj, _ = mod.variants(root)["candidate"]
    obj.weight = weights()[0]
    return obj


def samples(shape, seed):
    return (torch.randint(-64, 65, shape, generator=torch.Generator().manual_seed(seed)) / 64).bfloat16()


def inputs(n, feedback):
    # Poison surrounding storage and require the actual pointer offset to survive the split.
    owner = torch.full((n*12288+64,), -105., dtype=torch.bfloat16)
    qkvz = owner[32:-32].view(n, 12288)
    qkvz[:, :8192] = samples((n, 8192), 420 + feedback)
    qkvz[:, 8192:] = packed_gate(64 if n == 1 else 0, n)[1].reshape(n, 4096)
    log_a, a, b, bias = data(n, n == 1)
    return owner, qkvz, torch.cat([b, a], 1), (log_a, bias)


def prepare(produce, qkvz, ba, candidate):
    n = len(ba)
    is_view = candidate and n == 64
    calls = []

    def observer(*args, **kw):
        calls.append([t.data_ptr() for t in args if isinstance(t, torch.Tensor)])

    with patch.object(produce.kernel, "pre_run_hooks", [observer]):
        result = produce(qkvz, ba)
    qkv, z, b, a, core = result
    if n == 64:
        args = [b, a, core, ba] if is_view else [qkv, b, a, core, qkvz, ba]
        assert calls == [[t.data_ptr() for t in args]]
        assert len(set(calls[0])) == len(args)
    else:
        assert not calls and produce.last["route"] == "single_split"
    assert qkv.shape == (n, 8192) and torch.equal(qkv, qkvz[:, :8192])
    assert (qkv.data_ptr() == qkvz.data_ptr()) == (is_view or n == 1)
    assert z.data_ptr() == qkvz.data_ptr() + 16384 and torch.equal(z.view(n, 4096), qkvz[:, 8192:])
    assert torch.equal(b, ba[:, :32]) and torch.equal(a, ba[:, 32:])
    assert all(t.is_contiguous() for t in (b, a, core))
    assert core.shape == (n, 32, 128) and not core.count_nonzero()
    return result, dict(route=produce.last["route"], qkv_stride=qkv.stride(), z_stride=z.stride(),
                        qkv_copy_bytes=qkv.nbytes if calls and not is_view else 0)


def check_conv(x, w, old, state, y):
    n = len(x)
    history = torch.cat((old[0], x))
    assert torch.equal(history[-3:], state[0])
    value = history[:n].float() * w[0].float()
    for i in (1, 2, 3):
        value += history[i:i+n].float() * w[i].float()
    ref = (value / (1 + torch.exp(-value))).bfloat16()
    observed = y if n == 1 else y.transpose(0, 1).reshape(64, 8192)
    rel = (observed.float() - ref.float()).norm(dim=1) / ref.float().norm(dim=1)
    assert rel.max() <= 0.001
    return dict(max_relative_l2=float(rel.max()), differences=int((observed != ref).sum()))


def pipeline(produce, candidate, recurrent, norm, gate, convolution, split):
    conv_state = samples((1, 3, 8192), 93)
    w = samples((4, 8192), 35)
    cache = torch.zeros((4, 32, 128, 128), dtype=torch.float32)
    feedback, records, activations = 0, [], []
    for n in (64, 1):
        owner, qkvz, ba, (log_a, bias) = inputs(n, feedback)
        before = digest(owner), digest(ba)
        (x, z, b, a, core), info = prepare(produce, qkvz, ba, candidate)
        if candidate and n == 64:
            fallback = produce(qkvz, ba, enabled=False)
            assert produce.last["op"] == "ascend_fused_gdn_prepare"
            assert fallback[0].data_ptr() != x.data_ptr()
            assert all(torch.equal(left, right) for left, right in zip(fallback, (x, z, b, a, core)))
            del fallback

        old = conv_state.clone()
        y, info["conv"] = convolution(x, w, conv_state)
        info["reference"] = check_conv(x, w, old, conv_state, y)
        qkv = split[0](y, 16, 32) if n == 64 else split[1](y, 2048, 4096, 128, 128)
        assert all(t.untyped_storage().data_ptr() == y.untyped_storage().data_ptr() for t in qkv)
        info["recurrence_layout_copy_bytes"] = sum(t.nbytes for t in qkv if not t.is_contiguous())
        q, k, v = [t.contiguous() for t in qkv]
        assert q.shape == k.shape == (1, n, 16, 128) and v.shape == (1, n, 32, 128)
        g = torch.empty((n, 32))
        beta = torch.empty_like(a)
        args = (log_a, a, b, bias)
        assert gate(*(t.data_ptr() for t in (*args, g, beta)), n, (ct.c_uint64 * 4)()) == 0
        ref = gate_reference(args)
        torch.testing.assert_close(g.double(), ref[0], atol=3e-6, rtol=3e-6)
        assert torch.equal(beta, ref[1])
        decode = n == 1
        out, pages = recurrent.fused_recurrent_gated_delta_rule_fwd(
            q, k, v, g[None], beta[None], consumer.SCALE, cache if decode else cache[3:4],
            inplace_final_state=decode, ssm_state_indices=torch.tensor([3], dtype=torch.int32) if decode else None,
            use_qk_l2norm_in_kernel=True)
        if decode:
            assert pages.data_ptr() == cache.data_ptr()
        else:
            cache[3].copy_(pages[-1])
        assert not cache[:3].count_nonzero() and cache[3].isfinite().all()
        del pages
        def project(rows):
            assert rows.data_ptr() == core.data_ptr()
            return linear(rows), None

        layer = SimpleNamespace(norm=norm, out_proj=project, num_v_heads=32, tp_size=1, head_v_dim=128)
        projected = entry()(layer, out[0], z, core, n)
        assert projected.shape == (n, 2560) and projected.isfinite().all() and core.count_nonzero()
        assert before == (digest(owner), digest(ba))
        feedback = int(projected[-1].argmax())
        activations.append(dict(feedback=feedback, **{name: digest(t) for name, t in dict(
            qkv=x, z=z, b=b, a=a, g=g, beta=beta, conv=y, history=conv_state,
            readout=out, cache=cache, norm=core, projected=projected).items()}))
        records.append(info)
    return records, activations


@torch.no_grad()
def run(folder, root):
    assert __debug__
    torch.set_num_threads(1)
    variants = source.variants(root)
    info = json.loads((GDN / "evidence" / ARCH / "ascendc.json").read_text())["live"]
    gate = build(GDN / "bridge" / ARCH, root, "live", info)
    stages = consumer.module(root, False), normalizer(root), gate, conv.build(root), splitters(root)
    left, a = pipeline(variants["original"], False, *stages)
    right, b = pipeline(variants["candidate"], True, *stages)
    assert a == b
    report = dict(arch=ARCH, torch=torch.__version__, triton=source.triton.__version__,
                  fla_stride_reference=source.FLA, device_runtime=False, original=left, candidate=right,
                  gate_source=info["sha256"], activations=a)
    (folder / "packed.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]), Path(tmp))

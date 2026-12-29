"""Execute the grouped, head-first prefill and the unchanged indexed successor."""
from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as chain
from project import digest, entry, linear
import source_heads
from triton.runtime.interpreter import interpreter_builder as builder


def expected(tile, head, view):
    # Reference storage offsets from [token,head,128] or [head,token,128].
    start = (head * 128 + tile * 32) * 128
    yield "h0", start, 4096
    for t in range(64):
        qk = (head // 2 * 64 + t) if view else (t * 16 + head // 2)
        v = (head * 64 + t) if view else (t * 32 + head)
        yield "q", qk * 128, 128
        yield "k", qk * 128, 128
        yield "v", v * 128 + tile * 32, 32
        yield "g", t * 32 + head, 1
        yield "beta", t * 32 + head, 1
        yield "o", (t * 32 + head) * 128 + tile * 32, 32
        if not view:
            yield "ht", t * 32 * 128 * 128 + start, 4096
    if view:
        yield "ht", start, 4096


def prefill(impl, views, y, g, beta, initial, view):
    kernel = impl.fused_recurrent_gated_delta_rule_fwd_kernel.fn
    tensors, pending, counts = {}, {}, Counter()
    qkv = views if view else tuple(t.contiguous() for t in views)
    assert all(t.stride()[1:] == (128,8192,1) for t in views)
    assert [t.data_ptr()-y.data_ptr() for t in views] == [0, 16*64*256, 32*64*256]
    saved = digest(y)
    pages = 1 if view else 64

    def before(**args):
        assert not pending and args.get("GROUPED_FINAL", False) == view
        assert not args["INPLACE_FINAL_STATE"] and args["USE_INITIAL_STATE"]
        assert args["H"] == 16 and args["HV"] == 32 and args["T"] == 64
        assert all(args[k].data_ptr() == t.data_ptr() for k, t in zip(("q","k","v"), qkv))
        assert args["ht"].shape == (pages, 32, 128, 128) and args["ht"].dtype == torch.float32
        assert args["h0"].data_ptr() == initial.data_ptr() != args["ht"].data_ptr()
        tensors.update(args)
        for i in range(4):
            for h in range(32):
                pending[0, i, h] = expected(i, h, view)

    def check(ptrs, mask, write):
        name, start, n = next(pending[builder.grid_idx])
        assert write == (name in ("ht", "o"))
        t = tensors[name]
        width = t.element_size()
        visible = ptrs.data.ravel()[mask.data.ravel().astype(bool)]
        assert visible.size == n and int(visible[0]) == t.data_ptr()+start*width, (name, start)
        if n > 1:
            assert np.all(np.diff(visible) == width)
        counts[name] += width*n

    old_load, old_store = builder.create_masked_load, builder.create_masked_store
    def read(ptrs, mask, *args, **kw):
        check(ptrs, mask, False)
        return old_load(ptrs, mask, *args, **kw)
    def write(ptrs, value, mask, *args, **kw):
        check(ptrs, mask, True)
        return old_store(ptrs, value, mask, *args, **kw)

    options = {"grouped_final": True} if view else {}
    with (patch.object(kernel, "pre_run_hooks", [before]),
          patch.object(builder, "create_masked_load", read),
          patch.object(builder, "create_masked_store", write)):
        out, states = impl.fused_recurrent_gated_delta_rule_fwd(
            *qkv, g[None], beta[None], chain.consumer.SCALE, initial,
            inplace_final_state=False, use_qk_l2norm_in_kernel=True, **options)
    assert all(next(it, None) is None for it in pending.values()) and len(pending) == 128
    assert states.data_ptr() == tensors["ht"].data_ptr() and out.data_ptr() == tensors["o"].data_ptr()
    assert digest(y) == saved and states.nbytes == counts["ht"] == pages * 2097152
    assert out.nbytes == counts["o"] == 64 * 4096 * 2
    traffic = dict(programs=len(pending), accessed_bytes=counts, allocated_state=states.nbytes,
                   layout_copy_bytes=sum(t.nbytes for t,u in zip(qkv,views) if t.data_ptr()!=u.data_ptr()))
    return out, states[-1].clone(), traffic


def pipeline(impl, use_view, producer, gate, norm, convolution, split):
    history = chain.samples((1, 3, 8192), 93)
    w = chain.samples((4, 8192), 35)
    cache = torch.zeros((4, 32, 128, 128), dtype=torch.float32)
    feedback = 0
    rows = []
    for n in (64, 1):
        owner, qkvz, ba, (log_a, bias) = chain.inputs(n, feedback)
        (x,z,b,a,core), _ = chain.prepare(producer, qkvz, ba, True)
        y, _ = convolution(x, w, history)
        g, beta = torch.empty(n, 32), torch.empty_like(a)
        assert gate(*(t.data_ptr() for t in (log_a,a,b,bias,g,beta)), n, (ct.c_uint64*4)()) == 0
        if n == 64:
            views = split[0](y, 16, 32)
            out, state, traffic = prefill(impl, views, y, g, beta, cache[3:4], use_view)
            cache[3].copy_(state)
        else:
            qkv = split[1](y, 2048, 4096, 128, 128)
            out, states = impl.fused_recurrent_gated_delta_rule_fwd(
                *qkv, g[None], beta[None], chain.consumer.SCALE, cache, inplace_final_state=True,
                ssm_state_indices=torch.tensor([3], dtype=torch.int32), use_qk_l2norm_in_kernel=True)
            assert states.data_ptr() == cache.data_ptr()
        assert not cache[:3].count_nonzero() and cache[3].isfinite().all()
        def project(t):
            assert t.data_ptr() == core.data_ptr()
            return linear(t), None
        layer = SimpleNamespace(norm=norm, out_proj=project, num_v_heads=32, tp_size=1, head_v_dim=128)
        result = entry()(layer, out[0], z, core, n)
        assert result.isfinite().all()
        feedback = int(result[-1].argmax())
        rows.append(dict(feedback=feedback, **{key:digest(t) for key,t in dict(
            qkv=x, z=z, b=b, a=a, g=g, beta=beta, conv=y, history=history,
            readout=out, cache=cache, norm=core, projected=result).items()}))
    return rows, traffic


@torch.no_grad()
def main(folder, tmp):
    assert __debug__
    torch.set_num_threads(1)
    producer = chain.source.variants(tmp)["candidate"]
    meta = json.loads((chain.GDN / "evidence" / chain.ARCH / "ascendc.json").read_text())["live"]
    stages = (producer, chain.build(chain.GDN / "bridge" / chain.ARCH, tmp, "live", meta),
              chain.normalizer(tmp), chain.conv.build(tmp), chain.splitters(tmp))
    base, old = pipeline(chain.consumer.module(tmp, False), False, *stages)
    candidate, new = pipeline(source_heads.module(tmp), True, *stages)
    assert base == candidate
    assert old["layout_copy_bytes"] == 1048576 and not new["layout_copy_bytes"]
    prior = json.loads((HERE.parent / "evidence" / chain.ARCH / "packed.json").read_text())["activations"]
    report = dict(arch=chain.ARCH, triton=chain.source.triton.__version__, original=old, candidate=new,
                  outputs=base, archived_match=[a==b for a,b in zip(prior,base)])
    print(old, new, flush=True)
    (folder / "heads.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(sys.argv[1]), Path(temp))

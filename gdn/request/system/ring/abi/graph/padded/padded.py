# SPDX-License-Identifier: Apache-2.0
"""Only padded decode handoffs. No model, native operator or ABI replay."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import bridge
from bridge import HERE, dispatch, prepare, req, torch
from source_graph import PIN
from torch.overrides import TorchFunctionMode


class Writes(TorchFunctionMode):
    def __init__(self, buffers):
        self.dst = [t.data_ptr() for t in buffers]
        self.counts = Counter()

    def __torch_function__(self, fn, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        target = None
        if fn in (torch.Tensor.copy_, torch.Tensor.fill_):
            target = args[0]
        elif fn is torch.sub:
            target = kwargs.get("out")
        if target is not None and target.numel() and target.untyped_storage().data_ptr() in self.dst:
            self.counts[fn.__name__] += 1
        return fn(*args, **kwargs)


class Launch:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def __getitem__(self, grid):
        def run(*args, **kw):
            inputs = [[list(t.shape), str(t.dtype)] for t in args if isinstance(t, torch.Tensor)]
            self.calls.append(dict(grid=list(grid), kwargs=kw.copy(), tensors=inputs))
            if "multibuffer" in kw:
                assert kw.pop("multibuffer") is False and kw.pop("unit_flag") is False
            return self.fn[grid](*args, **kw)
        return run


def context(api, runner, owner, align):
    t = runner.block_tables
    # An initialized context retains the persistent batch-order table address.
    ctx = NS(is_initialized=True, block_table_stride_req=prepare.WIDTH, block_size=prepare.BLOCK,
             aligned_state_indices=torch.full((1, 4, 1), -27, dtype=torch.int32),
             block_table_ptrs=t.block_table_ptrs[1:].view(torch.int64),
             aligned_index_block_table_ptrs=t.input_block_table_ptrs[1:].view(torch.int64))
    ctx.compute_aligned_state_indices = MethodType(align.compute_aligned_state_indices, ctx)
    state = api.AscendMambaHybridModelState()
    state.vllm_config = runner.vllm_config
    state.max_model_len = prepare.MODEL_LEN
    state._mamba_group_ids, state._mamba_spec, state._mamba_ctx = [1], "gdn", ctx
    state.prefix_caching = True
    state.recoverssm = None
    state.with_idle_dp_attn_metadata = lambda value: value
    state._check_finegrained_tp_idle_graph_step = lambda mode: None
    # The constructor is bypassed here. V2 tests for this attribute before
    # gathering, including when the original value is None.
    owner.mamba_aligned_state_indices = None
    owner.graph_state_updater = object()  # no compatible follower groups
    group = api.AttentionGroup(None, ["gdn"], "gdn", 1, metadata_builders=[owner])
    buffers = (owner.non_spec_state_indices_tensor, owner.non_spec_query_start_loc,
               owner.non_spec_actual_seq_lengths)
    return NS(state=state, owner=owner, ctx=ctx, group=group, buffers=buffers,
              addresses=[t.data_ptr() for t in buffers])


def inputs(rt, runner, module, rows, prior):
    sched, batch, desc = bridge.select(rt, runner, rows, prior)
    env = runner._prepare_inputs_impl.__globals__
    saved = env["_single_decode"]
    assert saved is not None
    fused = Launch(saved)
    env["_single_decode"] = fused
    try:
        b = runner.prepare_inputs(sched, batch, desc, 0)
    finally:
        env["_single_decode"] = saved
    assert not fused.calls
    assert b.num_reqs == b.num_tokens == 1 and b.num_tokens_after_padding == b.num_reqs_after_padding == rows
    assert b.positions.tolist() == [prior] + [0] * (rows - 1)
    assert b.query_start_loc.tolist() == b.query_start_loc_np.tolist() == list(range(rows + 1))
    assert b.seq_lens.tolist() == b.seq_lens_np[:rows].tolist() == [prior + 1] + [0] * (rows - 1)
    t = runner.block_tables
    logical = prior // prepare.BLOCK
    t.num_blocks.gpu[:, req.ROW] = logical + 1
    t.pages[1][req.ROW, :logical].zero_()
    t.slot_mappings.fill_(-71)
    with prepare.observe(module, True, 2048) as trace:
        gathered, mappings = runner.prepare_attn(b)
    assert [e["name"] for e in trace["launches"]] == ["gather", "window"]
    assert [e["grid"] for e in trace["launches"]] == [[2, rows], [2, 2]]
    assert gathered[1].data_ptr() == t.input_block_tables[1].data_ptr()
    assert gathered[1].shape == (rows, prepare.WIDTH) and not gathered[1][1:].count_nonzero()
    page = int(t.pages[1][req.ROW, logical])
    assert page == int(gathered[1][0, logical]) and mappings.shape == (2, rows)
    assert mappings[1, 0] == page * prepare.BLOCK + prior % prepare.BLOCK
    assert (t.slot_mappings[:, 1:] == -1).all()
    upstream = dict(selected=dispatch._descriptor(desc), single_launches=fused.calls, attention=trace["launches"],
                    position=prior, seq_lens=b.seq_lens.tolist(), query=b.query_start_loc.tolist(),
                    work_table_shape=list(gathered[1].shape), slots=mappings.tolist(), page=page)
    return b, desc, gathered, mappings, upstream


def handoff(api, backend, obj, b, desc, tables, slots, page):
    rows = desc.num_reqs
    calls = []
    unpad = api.AscendCommonAttentionMetadata.unpadded

    def inspect(common, tokens, actual):
        m = unpad(common, tokens, actual)
        assert common.num_reqs == common.num_input_tokens == rows
        assert tokens == actual == m.num_reqs == m.num_actual_tokens == 1
        assert common.seq_lens.data_ptr() == b.seq_lens.data_ptr() == m.seq_lens.data_ptr()
        assert common.query_start_loc.data_ptr() == b.query_start_loc.data_ptr() == m.query_start_loc.data_ptr()
        assert m.query_start_loc.tolist() == m.query_start_loc_cpu.tolist() == [0, 1]
        assert m.seq_lens.tolist() == m.seq_lens_cpu_upper_bound.tolist() == [int(b.positions[0]) + 1]
        assert m.seq_lens_cpu_upper_bound.data_ptr() == b.seq_lens_np.ctypes.data
        assert m.is_prefilling.tolist() == [False]
        assert m.block_table_tensor is tables[1] and m.slot_mapping.data_ptr() == slots[1].data_ptr()
        assert m.slot_mapping.numel() == rows and m.num_input_tokens == rows
        calls.append(dict(query=m.query_start_loc.tolist(), seq_lens=m.seq_lens.tolist(),
                          actual=actual, graph_rows=common.num_reqs, shares_inputs=True))
        return m

    config = NS(kv_cache_groups=[None, None], global_kv_cache_groups=None)
    for i, t in enumerate(obj.buffers):
        t.fill_(-100 - i - rows)
    before = [t.clone() for t in obj.buffers]
    obj.ctx.aligned_state_indices.fill_(-27)
    with patch.object(api.AscendCommonAttentionMetadata, "unpadded", inspect), Writes(obj.buffers) as writes:
        metadata = obj.state.prepare_attn(b, desc.cg_mode, tables, slots, [[], [obj.group]], config)
    assert len(calls) == 1
    meta = metadata["gdn"]
    assert meta.gdn_num_reqs == meta.num_decode_tokens == meta.num_decodes == 1
    assert meta.gdn_seq_lens.data_ptr() == b.seq_lens.data_ptr() and meta.gdn_graph_rows == rows
    aligned = obj.owner.mamba_aligned_state_indices
    assert aligned.data_ptr() == obj.ctx.aligned_state_indices.data_ptr()
    assert aligned[:, 0].tolist() == [page] + [0] * (rows - 1)
    assert obj.ctx.aligned_state_indices[:, rows:].eq(-27).all()
    decode = meta.non_spec_decode_metadata
    conv = decode.causal_conv1d
    states = backend._normalize_causal_cache_indices(conv.cache_indices)
    rec = backend._flatten_recurrent_state_indices(meta.non_spec_state_indices_tensor, meta.num_decode_tokens)
    query, lengths = conv.query_start_loc, decode.actual_seq_lengths
    assert query is meta.non_spec_query_start_loc
    assert states.tolist() == [page] + [0] * (rows - 1)
    assert rec.tolist() == [page] and states.data_ptr() == rec.data_ptr()
    assert query.tolist() == [0] + [1] * rows
    assert lengths.tolist() == [0, 1] + [0] * (rows - 1)
    views = (states, query, lengths)
    assert [t.data_ptr() for t in views] == obj.addresses and len(set(obj.addresses)) == 3
    for buf, prev, view in zip(obj.buffers, before, views, strict=True):
        n = view.numel()
        assert torch.equal(buf[n:], prev[n:])
    return dict(unpadded=calls[0], aligned=aligned[:, 0].tolist(), convolution=states.tolist(),
                query=query.tolist(), recurrent=rec.tolist(), lengths=lengths.tolist(),
                graph_shapes=[list(t.shape) for t in views], graph_strides=[list(t.stride()) for t in views],
                stable_addresses=True, untouched_suffix=True), dict(writes.counts)


@torch.no_grad()
def main(root, out):
    assert __debug__
    torch.set_num_threads(1)
    ops, align = bridge.stage(root / "graph")
    ops._single_gdn_graph_inputs = graph_calls = Launch(ops._single_gdn_graph_inputs)
    align._aligned_indices_kernel = align_calls = Launch(align._aligned_indices_kernel)
    variants = [bridge.builder(root / "graph", ops, enabled) for enabled in (False, True)]
    rt, api = bridge.runtime([backend for _, backend in variants])
    runner, module = bridge.worker(root / "worker", rt)
    contexts = [context(api, runner, owner, align) for owner, _ in variants]
    steps = []
    for rows, prior in ((4, 127), (2, 128)):
        b, desc, tables, slots, upstream = inputs(rt, runner, module, rows, prior)
        outputs, counts = [], []
        for enabled, ((_, backend), obj) in enumerate(zip(variants, contexts, strict=True)):
            before = len(graph_calls.calls)
            result, writes = handoff(api, backend, obj, b, desc, tables, slots, upstream["page"])
            assert len(graph_calls.calls) == before + enabled
            assert align_calls.calls[-1]["grid"] == [rows, 1]
            outputs.append(result)
            counts.append(writes)
        assert outputs[0] == outputs[1] and counts == [{"copy_": 4, "fill_": 1, "sub": 1}, {}], counts
        steps.append(dict(upstream=upstream, views=outputs[1], original_writes=counts[0], candidate_writes=counts[1]))
    assert steps[0]["views"]["recurrent"] != steps[1]["views"]["recurrent"]
    assert len(align_calls.calls) == 4 and len(graph_calls.calls) == 2
    data = dict(arch=platform.machine(), assumed_capture_complete=True, device_runtime=False,
                ascend=req.ASCEND["rev"], vllm=req.VLLM, sources={**dispatch.BLOBS, **bridge.BLOBS},
                sources_graph=PIN, sources_tables=prepare.joined.src.PIN,
                builder_patch=hashlib.sha256((HERE.parent / "builder.patch").read_bytes()).hexdigest(),
                steps=steps, launches=graph_calls.calls, align=align_calls.calls)
    (out / "padding.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("verified padded V2 graph handoffs", [step["views"] for step in steps], flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[2]))

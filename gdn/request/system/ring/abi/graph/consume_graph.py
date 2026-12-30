# SPDX-License-Identifier: Apache-2.0
"""Feed graph-owned tensors into the delayed FLA launcher and recurrent step."""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("stable_update_replay", HERE.parent / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
from source_graph import PIN, prepare, builder, stage, torch
from torch.utils._python_dispatch import TorchDispatchMode

flow = replay.shared.flow
single = flow.single
req = single.req
sha = replay.shared.sha


class Writes(TorchDispatchMode):
    """Count non-empty ATen writes to graph storage, excluding the CPU interpreter."""
    def __init__(self, buffers):
        super().__init__()
        self.targets = {v.data_ptr() for v in buffers}
        self.counts = Counter()
        assert len(self.targets) == 3

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        dst = None
        if func in (torch.ops.aten.copy_.default, torch.ops.aten.fill_.Scalar):
            dst = args[0]
        elif func == torch.ops.aten.sub.out:
            dst = kwargs["out"]
        if dst is not None and dst.numel() and dst.untyped_storage().data_ptr() in self.targets:
            self.counts[str(func)] += 1
        return func(*args, **kwargs)


class Launch:
    def __init__(self, fn, align=False):
        self.fn, self.align = fn, align
        self.calls = []

    def __getitem__(self, grid):
        def call(*args, **kw):
            if self.align:
                assert grid == (1, 1)
                assert kw.pop("multibuffer") is False and kw.pop("unit_flag") is False
            else:
                assert grid == (1,) and kw["PAD"] == 0
            self.calls.append(dict(grid=list(grid), kwargs=kw,
                                   tensors=[[list(t.shape), str(t.dtype)] for t in args if isinstance(t, torch.Tensor)]))
            return self.fn[grid](*args, **kw)
        return call


def handoff(root, ops, align, trace, engine, enabled, report):
    owner, api = builder(root, ops, enabled)
    buffers = (owner.non_spec_state_indices_tensor, owner.non_spec_query_start_loc,
               owner.non_spec_actual_seq_lengths)
    addresses = [t.data_ptr() for t in buffers]
    ctx = NS(is_initialized=True, aligned_state_indices=torch.full((1, 4, 1), -11, dtype=torch.int32),
             block_table_ptrs=torch.empty(1, dtype=torch.int64), block_table_stride_req=prepare.WIDTH,
             block_size=prepare.BLOCK)
    ctx.aligned_index_block_table_ptrs = ctx.block_table_ptrs

    def bind(b):
        assert b is trace["batch"] and b.num_tokens == b.num_reqs == 1
        table = trace["state_table"]
        assert table.stride() == (prepare.WIDTH, 1) and b.num_reqs_after_padding == 1
        ctx.block_table_ptrs[0] = table.data_ptr()
        aligned = align.compute_aligned_state_indices(ctx, b.seq_lens, 1)
        owner.mamba_aligned_state_indices = aligned[0]
        assert torch.equal(aligned[0, :, 0], trace["indices"])
        assert ctx.aligned_state_indices[0, 1:].eq(-11).all()
        # V2 supplies the live views. No new query or state-index tensor here.
        m = NS(num_reqs=b.num_reqs_after_padding, num_actual_tokens=b.num_tokens, max_query_len=1,
               seq_lens=b.seq_lens, seq_lens_cpu_upper_bound=torch.as_tensor(b.seq_lens_cpu_upper_bound),
               query_start_loc=b.query_start_loc, query_start_loc_cpu=torch.as_tensor(b.query_start_loc_np),
               is_prefilling=torch.tensor([b.has_prefill]), block_table_tensor=table)
        assert not b.has_prefill
        assert not set(addresses) & {aligned.data_ptr(), m.query_start_loc.data_ptr()}
        for t in buffers:
            t.fill_(-71)
        with Writes(buffers) as writes:
            meta = owner.build(0, m, num_actual_reqs=b.num_reqs)
        want = {} if enabled else {"aten.copy_.default": 3, "aten.sub.out": 1}
        assert writes.counts == want, writes.counts
        decode = meta.non_spec_decode_metadata
        conv = decode.causal_conv1d
        state = api._normalize_causal_cache_indices(conv.cache_indices)
        rec = api._flatten_recurrent_state_indices(meta.non_spec_state_indices_tensor, meta.num_decode_tokens)
        q, lengths = conv.query_start_loc, decode.actual_seq_lengths
        assert meta.gdn_num_reqs == meta.gdn_graph_rows == 1 and meta.non_spec_query_start_loc is q
        assert rec.data_ptr() == state.data_ptr() and torch.equal(rec, trace["indices"])
        assert [t.data_ptr() for t in (state, q, lengths)] == addresses
        assert torch.equal(q, b.query_start_loc) and q.tolist() == lengths.tolist() == [0, 1]
        for t, n in zip(buffers, (1, 2, 2), strict=True):
            assert t[n:].eq(-71).all()
        engine.graph_conv, engine.graph_state, engine.graph_lengths = (q, state), rec, lengths
        report.append(dict(position=b.positions.item(), state=rec.tolist(), query=q.tolist(),
                           lengths=lengths.tolist(), aten=writes.counts))
        return rec
    return bind


def boundary(root, ops):
    # Test padding with a nonzero start separately from the one-row recurrent ABI.
    owner, api = builder(root, ops, True)
    state = torch.tensor([7], dtype=torch.int32)
    query = torch.tensor([3, 4], dtype=torch.int32)
    buffers = [torch.full((6,), -32, dtype=torch.int32) for _ in range(3)]
    expect = [t.clone() for t in buffers]
    result = []
    for rows in (4, 2):
        api._materialize_graph_request_tensor(expect[0], state, 1, rows, api.NULL_BLOCK_ID)
        q = api._materialize_graph_query_start_loc(expect[1], query, 1, rows)
        api._build_actual_seq_lengths(q, rows, expect[2])
        assert api.prepare_single_gdn_graph_inputs(state, query, *buffers, rows, api.NULL_BLOCK_ID)
        assert all(torch.equal(x, y) for x, y in zip(buffers, expect, strict=True))
        result.append(dict(rows=rows, outputs=[t.tolist() for t in buffers]))
        state.add_(1)
        query.add_(2)
    assert not api.prepare_single_gdn_graph_inputs(state, query, *buffers, 3, api.NULL_BLOCK_ID)
    return result


def main(root, out):
    ops, align = stage(root / "sources")
    align._aligned_indices_kernel = align_calls = Launch(align._aligned_indices_kernel, True)
    ops._single_gdn_graph_inputs = graph_calls = Launch(ops._single_gdn_graph_inputs)
    worker = []
    observations = {}
    verify, run = flow.verify_worker, single.run

    def verify_worker(work):
        classes, buffers = verify(work)
        worker.append(prepare.workers(work, req, classes["single"])[1])
        return classes, buffers

    def observed(cls, buffers, state, gate, flatten, enabled, engine):
        candidate = bool(observations)
        label = "candidate" if candidate else "original"
        assert enabled and label not in observations
        child, module = worker[0]
        steps = []
        with prepare.drive(req, module, True, 2048) as trace:
            engine.bind_graph = handoff(root / "sources", ops, align, trace, engine, candidate, steps)
            result = run(child, buffers, state, gate, flatten, enabled, engine)
            assert len(steps) == 15 and len(trace["launches"]) == 17
            assert len(graph_calls.calls) == (15 if candidate else 0)
            observations[label] = dict(steps=steps, tables=prepare.snapshot(trace))
        return result

    with patch.object(flow, "verify_worker", verify_worker), patch.object(single, "run", observed):
        replay.main(root, out)
    raw = out / "abi.json"
    data = json.loads(raw.read_text())
    assert len(align_calls.calls) == 30 and all(c == graph_calls.calls[0] for c in graph_calls.calls)
    left, right = observations.values()
    assert left["tables"] == right["tables"]
    for l, r in zip(left["steps"], right["steps"], strict=True):
        assert {**l, "aten": {}} == r
    edge = boundary(root / "sources", ops)
    assert len(graph_calls.calls) == 17
    data.update(graph=observations, sources_graph=PIN, boundary=edge, aligned_calls=len(align_calls.calls),
                launches=graph_calls.calls, kernel_patch=sha(HERE / "builder.patch"),
                table_patch=sha(prepare.HERE / "join.patch"), stable_addresses=True)
    (out / "graph.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    raw.unlink()
    print("verified stable inputs", len(left["steps"]), graph_calls.calls[0], flush=True)


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as work:
        main(Path(work), Path(sys.argv[2]))

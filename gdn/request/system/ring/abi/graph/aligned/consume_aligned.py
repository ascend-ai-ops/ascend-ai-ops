# SPDX-License-Identifier: Apache-2.0
"""Drive actual V2 model-state fan-out and consume the delivered stable tensors."""
import ast
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import consume_graph as graph
from consume_graph import torch, flow, prepare, req, replay, single, sha
from joined_source import stage, base, HYBRID, PIN

sys.path.insert(0, str(HERE.parent / "padded"))
import padded
from padded import bridge, Launch

assert bridge.req is req and bridge.single is single


def bind(obj, backend, rt, engine, trace, steps, b):
    assert b is trace["batch"] and b.num_tokens == b.num_reqs == b.num_reqs_after_padding == 1
    t = trace["runner"].block_tables
    tables = tuple(table[:1] for table in t.input_block_tables)
    slots = t._get_slot_mapping_view(1)
    assert tables[1].data_ptr() == trace["state_table"].data_ptr() and not b.has_prefill
    for buf in obj.buffers:
        buf.fill_(-71)
    obj.ctx.aligned_state_indices.fill_(-27)
    config = NS(kv_cache_groups=[None, None], global_kv_cache_groups=None)
    with graph.Writes(obj.buffers) as writes:
        meta = obj.state.prepare_attn(b, rt.CUDAGraphMode.FULL, tables, slots, [[], [obj.group]], config)["gdn"]
    assert not writes.counts and meta.gdn_graph_rows == meta.gdn_num_reqs == 1
    assert meta.gdn_seq_lens.data_ptr() == b.seq_lens.data_ptr()
    aligned = obj.owner.mamba_aligned_state_indices
    assert aligned.data_ptr() == obj.ctx.aligned_state_indices.data_ptr()
    assert torch.equal(aligned[:, 0], trace["indices"]) and obj.ctx.aligned_state_indices[:, 1:].eq(-27).all()
    decode = meta.non_spec_decode_metadata
    conv = decode.causal_conv1d
    state = backend._normalize_causal_cache_indices(conv.cache_indices)
    rec = backend._flatten_recurrent_state_indices(meta.non_spec_state_indices_tensor, meta.num_decode_tokens)
    q, lengths = conv.query_start_loc, decode.actual_seq_lengths
    assert [x.data_ptr() for x in (state, q, lengths)] == obj.addresses
    assert state.data_ptr() == rec.data_ptr() and torch.equal(rec, trace["indices"])
    assert q is meta.non_spec_query_start_loc and torch.equal(q, b.query_start_loc)
    assert q.tolist() == lengths.tolist() == [0, 1]
    for t, n in zip(obj.buffers, (1, 2, 2), strict=True):
        assert t[n:].eq(-71).all()
    engine.graph_conv, engine.graph_state, engine.graph_lengths = (q, state), rec, lengths
    steps.append(dict(position=b.positions.item(), state=rec.tolist(), query=q.tolist(),
                      lengths=lengths.tolist(), host_writes=writes.counts))
    return rec


def boundary(api, owner, ops):
    # Deliberately distinguish the per-request table from the batch-ordered table.
    table = torch.tensor([[33, 7, 19]], dtype=torch.int32)
    wrong = torch.tensor([[41, 11, 23]], dtype=torch.int32)
    aligned = torch.full((1, 4, 1), -19, dtype=torch.int32)
    ctx = NS(aligned_index_block_table_ptrs=torch.tensor([table.data_ptr()], dtype=torch.int64),
             block_table_ptrs=torch.tensor([wrong.data_ptr()], dtype=torch.int64), is_initialized=True,
             block_table_stride_req=3, block_size=128, aligned_state_indices=aligned)
    b = NS(query_start_loc=torch.tensor([3, 4], dtype=torch.int32), seq_lens=torch.tensor([129], dtype=torch.int32))
    values = [torch.full((n,), -19, dtype=torch.int32) for n in (4, 5, 5)]
    view = base.cpu_launch(ops, True)(ctx, b, *values)
    assert view.data_ptr() == aligned.data_ptr() and aligned.flatten().tolist() == [7, -19, -19, -19]
    assert [v.tolist() for v in values] == [[7, -19, -19, -19], [3, 4, -19, -19, -19], [3, 1, -19, -19, -19]]
    ready = (owner, view[0], b.query_start_loc)
    packet = api._PreparedGDNBatch(torch.tensor([False]), prepared=ready)
    assert "prepared_gdn_inputs" not in packet.get_extra_attn_kwargs(object(), 1)
    assert packet.get_extra_attn_kwargs(owner, 1)["prepared_gdn_inputs"][0] is ready[1]
    assert "prepared_gdn_inputs" not in packet.get_extra_attn_kwargs(owner, 1)
    return dict(length=129, query=[3, 4], lengths=[3, 1], page=7, wrong_page=11, single_use=True)


def main(root, out):
    sources = root / "sources"
    ops, align = stage(sources)
    align._aligned_indices_kernel = gather = Launch(align._aligned_indices_kernel)
    ops._single_gdn_graph_inputs = materialize = Launch(ops._single_gdn_graph_inputs)
    ops._aligned_single_gdn_graph = joined = Launch(ops._aligned_single_gdn_graph)
    variants = []
    for enabled in (False, True):
        with patch.dict(os.environ, VLLM_ASCEND_JOIN_ALIGNED_GDN=str(int(enabled))):
            variants.append(base.builder(sources, ops, True))
        assert variants[-1][1]._JOIN_ALIGNED_GDN == enabled
        variants[-1][0].mamba_aligned_state_indices = None
    rt, api = bridge.runtime([v[1] for v in variants], ast.parse((sources / HYBRID).read_bytes()))
    verify, run, attach = flow.verify_worker, single.run, prepare.bind
    observations, worker = {}, []

    def verify_worker(work):
        classes, buffers = verify(work)
        worker.append(prepare.workers(work, req, classes["single"])[1])
        return classes, buffers

    def attach_runner(runner, table, capacity, candidate, trace):
        trace["runner"] = runner
        runner.vllm_config.num_scheduled_spec_tokens = 0
        return attach(runner, table, capacity, candidate, trace)

    def observed(cls, buffers, state, gate, flatten, enabled, engine):
        candidate = bool(observations)
        label = "candidate" if candidate else "original"
        owner, backend = variants[candidate]
        child, module = worker[0]
        steps = []
        before = [len(x.calls) for x in (gather, materialize, joined)]
        with prepare.drive(req, module, True, 2048) as trace:
            obj = None

            def publish(b):
                nonlocal obj
                if obj is None:
                    obj = padded.context(api, trace["runner"], owner, align)
                return bind(obj, backend, rt, engine, trace, steps, b)

            engine.bind_graph = publish
            result = run(child, buffers, state, gate, flatten, enabled, engine)
            counts = [len(x.calls) - n for x, n in zip((gather, materialize, joined), before, strict=True)]
            assert counts == ([0, 0, 15] if candidate else [15, 15, 0]), counts
            observations[label] = dict(steps=steps, tables=prepare.snapshot(trace), submissions=counts)
        return result

    with patch.object(flow, "verify_worker", verify_worker), patch.object(single, "run", observed), \
            patch.object(single.dispatch, "_runtime", return_value=rt), patch.object(prepare, "bind", attach_runner):
        replay.main(root, out)
    raw = out / "abi.json"
    data = json.loads(raw.read_text())
    prior = HERE.parent / "evidence" / platform.machine() / "graph.json"
    archived = json.loads(prior.read_text())
    assert data["variants"] == archived["variants"]
    for side in observations.values():
        assert side["steps"] == archived["graph"]["candidate"]["steps"]
        assert side["tables"] == archived["graph"]["candidate"]["tables"]
    assert len(joined.calls) == 15 and all(call == joined.calls[0] for call in joined.calls)
    launches = list(joined.calls)
    case = boundary(api, variants[1][0], ops)
    report = dict(arch=platform.machine(), prior=sha(prior), patch=sha(HERE / "aligned.patch"),
                  pins=PIN, dispatch={**single.dispatch.BLOBS, **bridge.BLOBS},
                  submissions={k: v["submissions"] for k, v in observations.items()},
                  launches=launches, boundary=case, all_steps_match=True, stable_addresses=True,
                  feedback=[s["channel"] for s in data["variants"]["candidate"]["request"]["steps"]])
    (out / "aligned.json").write_text(json.dumps(report, indent=2) + "\n")
    raw.unlink()
    print("verified aligned graph inputs", report["submissions"], flush=True)


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as work:
        main(Path(work), Path(sys.argv[2]))

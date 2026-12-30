# SPDX-License-Identifier: Apache-2.0
"""V2 FULL metadata for three planned GDN groups, without model execution."""
import ast
from copy import copy
import cProfile
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "host"))
from group_source import stage, base, HYBRID
import fixture
import plan

torch = fixture.torch
UPDATER = "vllm_ascend/ops/triton/mamba/graph_state.py"
BLOB = "455f642bdc78d18a927057e7aae6f7a470bdfcc2"
# Independent group-local state pages for the last token of block 0,
# first token of block 1 and a fresh first-column request reusing the row.
STEPS = ((127, [3, 5, 7]), (128, [11, 13, 17]), (64, [19, 23, 29]))


def updater():
    url = f"https://raw.githubusercontent.com/vllm-project/vllm-ascend/{base.src.ASCEND}/{UPDATER}"
    raw = subprocess.check_output(["curl", "-q", "-fsS", "--max-time", "35", "--retry", "2", url])
    assert sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == BLOB
    # On CPU, apply() checks the queued tuples and issues the real view
    # copies. No replacement for apply, no emulation of its NPU submission.
    cls, = fixture.dispatch._select(ast.parse(raw, UPDATER), "GDNGraphStateUpdater")
    namespace = dict(__name__=__name__, torch=torch)
    fixture.req.extract(UPDATER, [cls], namespace)
    return namespace[cls.name]


def make_case(root, ops, align, trees, data, layout, writer, enabled):
    with patch.dict(os.environ, VLLM_ASCEND_JOIN_ALIGNED_GDN="1", VLLM_ASCEND_JOIN_THREE_GDN=str(int(enabled))):
        leader, backend = base.builder(root, ops, True)
        hybrid = ast.parse((root / HYBRID).read_bytes(), HYBRID)
        api = fixture.model_state(trees, fixture.GRAPH, backend, hybrid)
    assert backend._SINGLE_GDN_GRAPH_INPUTS and backend._JOIN_ALIGNED_GDN and backend._JOIN_THREE_GDN == enabled
    obj = fixture.context(api, data.runner, leader, align)
    state, ctx = obj.state, obj.ctx
    del state.with_idle_dp_attn_metadata, state._check_finegrained_tp_idle_graph_step
    state.is_runtime_idle_dp_run = False
    ids = state._mamba_group_ids = layout["gdn_ids"]
    assert len(ids) == 3 and layout["state_slots"] == 1 and layout["block_size"] == ctx.block_size == 128
    state._mamba_spec = spec = ("gdn", ctx.block_size, layout["page_bytes"])
    groups = [[] for _ in layout["groups"]]
    # FA contributes a table and a mapping but no metadata builder in this slice.
    names, owners, buffers = [], [], []
    for i, gid in enumerate(ids):
        layers = layout["groups"][gid]["layers"]
        owner = leader if not i else copy(leader)
        if i:
            owner.non_spec_state_indices_tensor = torch.empty_like(leader.non_spec_state_indices_tensor)
            owner.non_spec_query_start_loc = torch.empty_like(leader.non_spec_query_start_loc)
            owner.non_spec_actual_seq_lengths = torch.empty_like(leader.non_spec_actual_seq_lengths)
        owner._conv_layer_name = layers[0]
        owner.kv_cache_spec = spec
        owner.graph_state_updater = writer()
        assert owner.mamba_aligned_state_indices is None and not owner.batch_follower_finalize
        groups[gid].append(api.AttentionGroup(None, layers, spec, gid, metadata_builders=[owner]))
        names.append(layers)
        owners.append(owner)
        buffers.append((owner.non_spec_state_indices_tensor, owner.non_spec_query_start_loc,
                        owner.non_spec_actual_seq_lengths))
    tables = tuple(torch.full_like(data.tables[1], -77) for _ in groups)
    # A request-order base must give different values if used accidentally.
    sources = [torch.full((4, ctx.block_table_stride_req), 99 + i, dtype=torch.int32) for i in ids]
    ctx.block_table_ptrs = torch.tensor([t.data_ptr() for t in sources], dtype=torch.int64)
    ctx.aligned_index_block_table_ptrs = torch.tensor([tables[i].data_ptr() for i in ids], dtype=torch.int64)
    ctx.aligned_state_indices = torch.full((3, 4, 1), -27, dtype=torch.int32)
    slots = torch.full((len(groups), 2048), -1, dtype=torch.int32)
    addresses = [[t.data_ptr() for t in group] for group in buffers]
    assert len({p for group in addresses for p in group} | {ctx.aligned_state_indices.data_ptr()}) == 10
    cfg = NS(kv_cache_groups=layout["groups"], global_kv_cache_groups=None)
    args = (data.batch, fixture.CUDAGraphMode.FULL, tables, slots[:, :1], groups, cfg)
    return NS(state=state, ctx=ctx, backend=backend, api=api, args=args, tables=tables, sources=sources,
              names=names, owners=owners, addresses=addresses, buffers=buffers, ids=ids, writer=writer,
              enabled=enabled)


def publish(case, position, expected):
    b, _, _, slots, _, _ = case.args
    b.positions[0] = b.num_computed_tokens_np[0] = position
    b.seq_lens[0] = b.seq_lens_np[0] = b.seq_lens_cpu_upper_bound[0] = position + 1
    column, offset = divmod(position, case.ctx.block_size)
    pages = dict(zip(case.ids, expected, strict=True))
    for gid, table in enumerate(case.tables):
        page = pages.get(gid, 41 + column)
        if column:
            table[0, 0] = 0 if gid in pages else 41
        table[0, column] = page
        slots[gid, 0] = page * 128 + offset
        if gid in pages:
            case.sources[case.ids.index(gid)][2, : column + 1] = table[0, : column + 1]
    for group in case.buffers:
        for t in group:
            t.fill_(-71)
    case.ctx.aligned_state_indices.fill_(-27)


def verify(case, meta, position, expected):
    aligned = case.ctx.aligned_state_indices
    assert aligned[:, 0, 0].tolist() == expected and aligned[:, 1:].eq(-27).all()
    assert len(meta) == 24 and set(meta) == {name for names in case.names for name in names}
    # Only the leader's request boundaries and actual lengths may be shared.
    _, query_ptr, length_ptr = case.addresses[0]
    result = []
    for i, (owner, names, page) in enumerate(zip(case.owners, case.names, expected, strict=True)):
        state_ptr = case.addresses[i][0]
        assert [t.data_ptr() for t in case.buffers[i]] == case.addresses[i]
        assert owner.mamba_aligned_state_indices.data_ptr() == aligned[i].data_ptr()
        assert owner.mamba_aligned_state_indices.item() == page
        for name in names:
            item = meta[name]
            assert item is meta[names[0]] and item.gdn_num_reqs == item.gdn_graph_rows == item.num_decode_tokens == 1
            assert item.gdn_seq_lens.data_ptr() == case.args[0].seq_lens.data_ptr()
            decode = item.non_spec_decode_metadata
            conv = decode.causal_conv1d
            state = case.backend._normalize_causal_cache_indices(conv.cache_indices)
            rec = case.backend._flatten_recurrent_state_indices(item.non_spec_state_indices_tensor, 1)
            assert state.data_ptr() == rec.data_ptr() == state_ptr and state.item() == rec.item() == page
            assert conv.query_start_loc is item.non_spec_query_start_loc
            assert conv.query_start_loc.data_ptr() == query_ptr and decode.actual_seq_lengths.data_ptr() == length_ptr
            assert conv.query_start_loc.tolist() == decode.actual_seq_lengths.tolist() == [0, 1]
        state, query, lengths = case.buffers[i]
        assert state[1:].eq(-71).all()
        used = 2 if i == 0 else 0
        assert query[used:].eq(-71).all() and lengths[used:].eq(-71).all()
        result.append(dict(gid=case.ids[i], layers=len(names), state=page, conv_and_recurrent_same_storage=True))
    return dict(position=position, groups=result, query=[0, 1], lengths=[0, 1],
                leader_query_and_lengths_shared=True, distinct_states=True, untouched_suffix=True)


def step(case, position, expected, launches):
    publish(case, position, expected)
    before = [len(hook.calls) for hook in launches.values()]
    profile = cProfile.Profile()
    with fixture.Writes([t for group in case.buffers for t in group]) as writes:
        meta = profile.runcall(case.state.prepare_attn, *case.args)
    counts = {tag: len(hook.calls) - n for (tag, hook), n in zip(launches.items(), before, strict=True)}
    assert counts == dict(gather=int(not case.enabled), inputs=int(not case.enabled),
                          single=0, three=int(case.enabled)), counts
    stats = profile.getstats()

    def called(fn):
        return sum(e.callcount for e in stats if e.code is fn.__code__)

    cls = case.backend.AscendGDNHostMetadataBuilder
    calls = dict(partition=called(case.api._partition_gdn_groups), build=called(cls.build),
                 updates=called(cls.update_block_table), apply=called(case.writer.apply))
    assert calls["partition"] >= 1 and calls["build"] == 1 and calls["updates"] == 2, calls
    assert calls["apply"] == int(not case.enabled), calls
    assert writes.counts == ({} if case.enabled else {"copy_": 2}), writes.counts
    return dict(output=verify(case, meta, position, expected), jit=counts, calls=calls,
                nonempty_graph_writes=dict(writes.counts))


def main(root, out):
    assert __debug__ and os.environ["TRITON_INTERPRET"] == "1"
    layout = plan.plan()
    trees, data, writer = fixture.sources(), fixture.restore(), updater()
    ops, align = stage(root)
    launches = {}
    for tag, module, fn in (("gather", align, "_aligned_indices_kernel"),
                            ("inputs", ops, "_single_gdn_graph_inputs"),
                            ("single", ops, "_aligned_single_gdn_graph"),
                            ("three", ops, "_aligned_three_gdn_graph")):
        launches[tag] = fixture.Launch(getattr(module, fn))
        setattr(module, fn, launches[tag])
    results = {}
    for label, enabled in (("baseline", False), ("candidate", True)):
        case = make_case(root, ops, align, trees, data, layout, writer, enabled)
        results[label] = [step(case, pos, pages, launches) for pos, pages in STEPS]
    assert [s["output"] for s in results["baseline"]] == [s["output"] for s in results["candidate"]]
    events = launches["three"].calls
    assert all(event["grid"] == [1, 3] for event in launches["gather"].calls)
    assert len(events) == 3 and all(event["grid"] == [1] and event["kwargs"] == dict(
        MAX_REQS=4, BLOCK=128, multibuffer=False, unit_flag=False) for event in events)
    record = dict(arch=platform.machine(), plan=layout, prior=data.prior, updater_blob=BLOB, launches=events,
                  baseline_launches={k: launches[k].calls for k in ("gather", "inputs")},
                  variants=results, all_steps_match=True, stable_addresses=True,
                  gather_source="batch_order", updater_path="cpu", interpreter=True, npu=False,
                  staged_sha256={p: sha256((root / p).read_bytes()).hexdigest() for p in (base.BUILDER, base.OP, HYBRID)})
    (out / "groups.json").write_text(json.dumps(record, indent=2) + "\n")
    print("verified", layout["gdn_ids"], "three positions, 24 GDN layers, stable graph inputs", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))

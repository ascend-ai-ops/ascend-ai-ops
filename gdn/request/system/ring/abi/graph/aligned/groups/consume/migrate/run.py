# SPDX-License-Identifier: Apache-2.0
"""Use upstream V2 align preprocessing and pre-copy before three GDN consumers."""
import ast
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import MethodType, ModuleType, SimpleNamespace as NS

os.environ["TRITON_INTERPRET"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import consume
from consume import fixture, replay, torch

plan = replay.plan
GPU = "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"
ARCH = platform.machine()


def reference(root, trees):
    # Stage actual text so Triton's interpreter can retrieve JIT source by line.
    _, raw = plan._fetch(plan.MAMBA)
    path = root / plan.MAMBA
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    mod = ModuleType("_gdn_migration_vllm")
    sys.modules[mod.__name__] = mod
    env = vars(mod)
    env.update(__file__=str(path), torch=torch, tl=replay.base.src.tl, triton=replay.base.src.triton,
               MambaBase=type("MambaBase", (), {}), MambaSpec=NS, MambaAttentionBackendEnum=NS(MAMBA2="MAMBA2"),
               is_conv_state_dim_first=lambda: False, _reinterpret_u64_as_i64=lambda x: ctypes.c_int64(x).value,
               get_conv_copy_spec=object(), get_temporal_copy_spec=object(), get_positional_copy_spec=object())
    tree = ast.parse(raw, str(path))
    select = fixture.dispatch._select
    tiles, = [n for n in tree.body if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", "") == "_TEMPORAL_TILES"]
    kernels = select(tree, "_memcpy_u64_tiled", "_copy_mamba_state_block",
                     "preprocess_mamba_align_fused_kernel", "precopy_mamba_align_fused_kernel")
    exec(compile(ast.Module(body=[tiles, *kernels], type_ignores=[]), str(path), "exec"), env)
    assert mod._TEMPORAL_TILES == 16
    ctx, = select(tree, "MambaSpecDecodeGPUContext")
    fixture.req.extract(path, select(tree, "_get_mamba_spec_for_layer", "_mamba2_ssm_scale_pages",
                                     "_get_mamba_gpu_state_copy_funcs") +
                        select(ctx, "_populate_metadata", "run_fused_precopy"), env)
    model, = select(trees[GPU], "MambaHybridModelState")
    fixture.req.extract(GPU, select(model, "preprocess_state"), env)
    return mod


def bind(ref, case, banks):
    ctx, state = case.ctx, case.state
    ctx.num_groups, ctx.num_states, ctx.mamba_group_ids = 3, 6, case.ids
    ctx.is_initialized, ctx.replayssm = False, None
    for field in ("base_addrs", "block_strides", "inner_sizes", "dim_row_stride"):
        setattr(ctx, "state_" + field, torch.zeros(ctx.num_states, dtype=torch.int64))
    for field in ("elem_sizes", "conv_widths", "group_indices", "dim_row_count"):
        setattr(ctx, "state_" + field, torch.zeros(ctx.num_states, dtype=torch.int32))
    # The three real layers already have interleaved views. Supply only the
    # layer/spec associations and the two identity tags used by the SD branch.
    groups = [None] * len(case.tables)
    layers = {}
    spec = NS(mamba_type="GDN_ATTN")
    for gid, names, bank in zip(case.ids, case.names, banks, strict=True):
        name = names[0]
        groups[gid] = NS(layer_names=[name], kv_cache_specs={name: spec})
        layers[name] = NS(kv_cache=[bank.conv, bank.state])
    config = NS(kv_cache_groups=groups)
    for table in case.sources:
        table.fill_(1)  # wrong request rows still point inside the cache
    ref._populate_metadata(ctx, config, layers, {spec.mamba_type: (ref.get_conv_copy_spec, ref.get_temporal_copy_spec)},
                           case.sources, [case.tables[gid] for gid in case.ids])
    assert ctx.is_initialized and ctx.state_group_indices.tolist() == [0, 0, 1, 1, 2, 2]
    assert ctx.state_conv_widths.tolist() == [3, 0] * 3 and ctx.state_inner_sizes.tolist() == [8192, 524288] * 3
    assert ctx.state_block_strides.tolist() == [banks[0].raw.stride(0)] * 6
    assert ctx.block_table_ptrs.tolist() == [t.data_ptr() for t in case.sources]
    assert ctx.aligned_index_block_table_ptrs.tolist() == [case.tables[i].data_ptr() for i in case.ids]
    assert len(set(ctx.block_table_ptrs.tolist() + ctx.aligned_index_block_table_ptrs.tolist())) == 6
    ctx.run_fused_precopy = MethodType(ref.run_fused_precopy, ctx)
    state._mamba_state_idx_gpu = torch.zeros(4, dtype=torch.int32)
    state._mamba_src_col_gpu = torch.full((4,), -1, dtype=torch.int32)
    state._mamba_src_off_gpu = torch.zeros(4, dtype=torch.int32)
    state.num_accepted_tokens_gpu = torch.ones(4, dtype=torch.int32)
    assert case.args[0].idx_mapping.tolist() == [2] and state._mamba_ctx is ctx and state.prefix_caching
    state._mamba_state_idx_gpu[2] = (consume.STEPS[0][0] - 1) // ctx.block_size
    return torch.zeros(4, dtype=torch.int32)


def migrate(ref, case, banks, computed, pos, pages, previous):
    batch, _, tables, _, _, config = case.args
    row = 2
    column = pos // case.ctx.block_size
    # Keep request-order pages alive when replay.publish clears batch column 0.
    # Its extra mirrored source writes go to separate scratch tables.
    sources = case.sources
    case.sources = [torch.empty_like(t) for t in sources]
    try:
        replay.publish(case, pos, pages)
    finally:
        case.sources = sources
    for gid, src, page in zip(case.ids, sources, pages, strict=True):
        src[row, column] = page
        assert src[0, column].item() == 1 and tables[gid][0, column].item() == page
        if column:
            assert tables[gid][0, 0].item() == 0
    old = [src[row, 0].item() for src in sources]
    assert old == consume.STEPS[0][1]
    computed[row] = int(batch.num_computed_tokens_np[0])
    before = [bank.raw.clone() for bank in banks]
    state = case.state
    ref.preprocess_state(state, batch, tables, config, computed)
    assert state._mamba_state_idx_gpu.tolist() == [0, 0, column, 0]
    assert state._mamba_src_col_gpu.tolist() == [-1, -1, 0, -1]
    assert state._mamba_src_off_gpu.tolist() == [0] * 4 and state.num_accepted_tokens_gpu.tolist() == [1] * 4
    for i, (bank, snapshot, src, dst) in enumerate(zip(banks, before, old, pages, strict=True)):
        if not column:
            assert torch.equal(bank.raw, snapshot)
        else:
            assert not torch.equal(snapshot[dst], snapshot[src])
            assert torch.equal(bank.raw[dst], snapshot[src]) and consume.digest(bank.raw[dst]) == previous[i]["after"]
            assert torch.equal(bank.raw[:dst], snapshot[:dst]) and torch.equal(bank.raw[dst + 1:], snapshot[dst + 1:])
    return dict(position=pos, request_slot=row, batch_row=0, src_column=0, dst_column=column,
                src_pages=old, dst_pages=pages, batch_column_zero=[tables[i][0, 0].item() for i in case.ids],
                other_pages_unchanged=True, changed_pages=3 if column else 0)


@torch.no_grad()
def main(root, out, configure=None):
    assert __debug__ and os.environ["TRITON_INTERPRET"] == "1"
    torch.set_num_threads(1)
    prior = HERE.parent / "evidence" / ARCH / "consume.json"
    saved = json.loads(prior.read_bytes())
    layout = json.loads((HERE.parents[1] / "evidence" / ARCH / "groups.json").read_bytes())["plan"]
    assert saved["all_steps_match"] and saved["page_bytes"] == layout["page_bytes"]
    assert saved["vllm"] == plan.VLLM == layout["vllm"] and saved["model"] == layout["model_revision"]
    trees, data = fixture.sources(), fixture.restore()
    ref = reference(root, trees)
    target = configure(root, ref) if configure else dict(name="vllm", revision=plan.VLLM)
    ref.preprocess_mamba_align_fused_kernel = decision = fixture.Launch(ref.preprocess_mamba_align_fused_kernel)
    ref.precopy_mamba_align_fused_kernel = transfer = fixture.Launch(ref.precopy_mamba_align_fused_kernel)
    sources = root / "sources"
    ops, align = replay.stage(sources)
    api = consume.helpers(sources, trees)
    pitch = layout["page_bytes"]
    update = consume.build_update(root / "ring", pitch)
    recurrent = consume.rec.module(root, False)
    assert update.header == saved["header_sha256"] and consume.rec.ORIGINAL == saved["recurrent_sha256"]
    assert data.prior == saved["prior"] and update.observer == saved["observer_sha256"]
    ops._aligned_three_gdn_graph = joined = fixture.Launch(ops._aligned_three_gdn_graph)
    case = replay.make_case(sources, ops, align, trees, data, layout, replay.updater(), True)
    banks = [consume.allocate(api, pitch, i, p) for i, p in enumerate(consume.STEPS[0][1])]
    computed = bind(ref, case, banks)
    common = (api.samples((1, 12288), 420)[:, :8192], api.samples((4, 8192), 35),
              torch.full((1, 32), -0.25), torch.full((1, 32), 0.5, dtype=torch.bfloat16))
    assert [consume.digest(t) for t in common] == saved["inputs"]
    steps, previous = [], []
    for (pos, pages), expected in zip(consume.STEPS, saved["variants"]["candidate"], strict=True):
        try:
            step = migrate(ref, case, banks, computed, pos, pages, previous)
        except Exception as exc:
            # Preserve the failed interpreter handoff, never substitute a host copy.
            failure = dict(arch=ARCH, target=target, position=pos, decision=decision.calls,
                           precopy=transfer.calls, error=type(exc).__name__, message=str(exc),
                           host_fallback=False, all_steps_match=False)
            (out / "migrate-failed.json").write_text(json.dumps(failure, indent=2) + "\n")
            raise
        meta = case.state.prepare_attn(*case.args)
        replay.verify(case, meta, pos, pages)
        previous = []
        for i, (bank, names, page) in enumerate(zip(banks, case.names, pages, strict=True)):
            item = consume.consume(api, update, recurrent, common, case.backend, meta[names[0]], bank, page)
            previous.append(dict(gid=case.ids[i], layer=names[0], **item))
        assert expected["position"] == pos
        # Compare byte digests, not floating-point reductions from different CPU models.
        for observed, archived in zip(previous, expected["groups"], strict=True):
            for key in ("gid", "layer", "page", "before", "after", "conv", "readout", "history", "state"):
                assert observed[key] == archived[key], (pos, observed["gid"], key)
        steps.append(dict(**step, groups=previous))
    assert len(decision.calls) == len(transfer.calls) == len(joined.calls) == 2
    assert all(c["grid"] == [1] and c["kwargs"] == dict(BLOCK_SIZE=256, MAMBA_BLOCK_SIZE=128) for c in decision.calls)
    assert all(c["grid"] == [1, 6, ref._TEMPORAL_TILES] and c["kwargs"]["COPY_BLOCK_SIZE"] == 1024
               and c["kwargs"]["TEMPORAL_TILES"] == ref._TEMPORAL_TILES for c in transfer.calls)
    report = dict(arch=ARCH, prior=sha256(prior.read_bytes()).hexdigest(), vllm=plan.VLLM, target=target,
                  mamba_blob=plan.BLOBS[plan.MAMBA], runtime="Triton CPU interpreter", steps=steps,
                  decision=decision.calls, precopy=transfer.calls, all_steps_match=True, npu=False)
    (out / "migrate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("verified", target, "request slot 2, batch row 0, three migrated pages", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        main(Path(work), Path(sys.argv[1]))

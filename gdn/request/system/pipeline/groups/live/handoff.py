# SPDX-License-Identifier: Apache-2.0
"""Follow the installed single-row producer through four tables, migration and recurrence."""
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pack
ASCEND = pack.GROUPS / "consume/migrate/ascend"
sys.path.insert(0, str(ASCEND))
import execute
from execute import migration as move, consume, replay, fixture

src, torch = replay.base.src, fixture.torch
ARCH = platform.machine()
OBSERVE = fixture.GRAPH / "padded/padded.py"
fixture.req.extract(OBSERVE, fixture.dispatch._select(ast.parse(OBSERVE.read_bytes()), "Launch"), globals())
LAUNCH = Launch


def receipt(root):
    report = pack.read(HERE.parent / "evidence/x86_64/three.json")
    prior = report["manifest"]
    assert report["restored"] and not report["npu"]
    manifest, _ = pack.base_kit(root)
    identities = pack.read(pack.GROUPS / "evidence" / ARCH / "groups.json")["staged_sha256"]
    combined = pack.combine(root, manifest, identities)
    assert sha256(combined).hexdigest() == prior["kit"]["combined.patch"]
    assert manifest["sources"] == prior["sources"]
    installed = root / "plugin/candidate"
    assert len(prior["sources"]) == 7
    for path, pin in prior["sources"].items():
        assert pack.digest(installed / path) == pin["patched"]
    return installed, report["sha256"]


def worker(root, installed):
    # Reuse only vLLM's base class and pointer conversion. Get the runner,
    # table class, gather and input kernels from the combined installation.
    cls, prepare, op = src.load(root / "loader", False)
    deps = {
        "vllm.v1.worker.gpu.block_table": NS(BlockTables=cls.__bases__[0], _load_ptr=op._load_ptr),
        "vllm.triton_utils": NS(tl=src.tl, triton=src.triton),
        "vllm.v1.attention.backends.utils": NS(PAD_SLOT_ID=-1),
    }
    with patch.dict(sys.modules, deps), patch.dict(os.environ, VLLM_ASCEND_JOIN_TABLE_SLOTS="1"):
        single = src._module("_live_input", installed / pack.stage.SINGLE)
        ops = src._module(src.OP[:-3].replace("/", "."), installed / src.OP)
        tables = src._module(src.TABLE[:-3].replace("/", "."), installed / src.TABLE)
    assert tables._gather_single_with_slots is ops._gather_single_with_slots and tables._JOIN_TABLE_SLOTS
    tables._gather_single_with_slots = gather = LAUNCH(ops._gather_single_with_slots)
    runner = installed / pack.stage.RUNNER
    node = src._select(ast.parse(runner.read_bytes()).body, "NPUModelRunner")
    node.body = [src._select(node.body, "prepare_attn")]
    ns = dict(GPUModelRunner=type("GPUModelRunner", (), {"prepare_attn": prepare}))
    fixture.req.extract(runner, [node], ns)
    obj = ns["NPUModelRunner"]()
    obj.pcp_manager, obj.input_buffers = None, NS(use_upstream_inputs=False)
    obj.block_tables = tables.AscendBlockTables.__new__(tables.AscendBlockTables)
    return NS(runner=obj, single=LAUNCH(single._prepare_single_decode), gather=gather, records=[], held=[])


def connect(driver, case):
    t = driver.runner.block_tables
    assert case.ids == [0, 1, 2] and len(case.tables) == 4
    t.pages = [*case.sources, torch.full_like(case.sources[0], 1)]
    t.num_kv_cache_groups = 4
    t.cp_size = 1
    t.has_sliding_window_groups = False
    t._num_dirty_rows = 1
    t.num_blocks = NS(gpu=torch.zeros((4, 4), dtype=torch.int32))
    t.input_block_tables = list(case.tables)
    t.slot_mappings = torch.full((4, 2048), -71, dtype=torch.int32)
    t._slot_mapping_views = None
    t.block_sizes_tensor = torch.full((4,), 128, dtype=torch.int32)
    t.slot_mapping_enabled = torch.ones(4, dtype=torch.bool)
    t.block_table_strides = torch.full((4,), 256, dtype=torch.int64)
    for buf in t.pages + t.input_block_tables:
        assert buf.size(1) == buf.stride(0) == 256
    t.block_table_ptrs = torch.tensor([a.data_ptr() for a in t.pages], dtype=torch.uint64)
    t.input_block_table_ptrs = torch.tensor([a.data_ptr() for a in t.input_block_tables], dtype=torch.uint64)
    for vec, stored in ((t.block_table_ptrs, case.ctx.block_table_ptrs),
                        (t.input_block_table_ptrs, case.ctx.aligned_index_block_table_ptrs)):
        assert vec[:3].tolist() == stored.tolist()


def publish(driver, case, computed, pos, pages):
    t = driver.runner.block_tables
    b, mode, _, _, groups, cfg = case.args
    row, col = 2, pos // 128
    requested = [*pages, 41 + col]
    for gid, page in enumerate(requested):
        t.pages[gid][row, col] = page
        t.num_blocks.gpu[gid, row] = col + 1
        t.input_block_tables[gid].fill_(-77)
    t.slot_mappings.fill_(-71)
    for group in case.buffers:
        for buf in group:
            buf.fill_(-71)
    case.ctx.aligned_state_indices.fill_(-27)
    b.num_computed_tokens_np[0] = computed[row] = pos
    b.seq_lens_np[0] = b.seq_lens_cpu_upper_bound[0] = pos + 1
    prompt = torch.full((4,), 64, dtype=torch.int32)
    sample = torch.arange(4, dtype=torch.int64).reshape(4, 1) + 1000 + pos
    mapping = torch.full((1,), -1, dtype=torch.int64)
    positions = torch.full((512,), -1, dtype=torch.int64)
    seq, query, tokens, logits, local = (torch.full((n,), -1, dtype=torch.int32) for n in (4, 6, 512, 2, 1))
    index = torch.full((1,), -1, dtype=torch.int64)
    padding = torch.ones(512, dtype=torch.bool)
    driver.single[(1,)](int(b.idx_mapping_np[0]), mapping, computed, prompt, sample, positions, seq, query,
                        tokens, logits, local, index, padding)
    assert mapping.tolist() == [row] and seq.tolist() == [pos + 1, 0, 0, 0]
    assert positions[0].item() == pos and tokens[0].item() == sample[row, 0].item()
    assert query.tolist() == [0, 1, 1, 1, 1, 1] and logits.tolist() == [0, 1]
    assert index.item() == local.item() == 0 and not padding[0] and padding[1:].all()
    b.idx_mapping = b.expanded_idx_mapping = mapping
    b.positions, b.input_ids, b.seq_lens = positions[:1], tokens[:1], seq[:1]
    b.query_start_loc, b.cu_num_logits = query[:2], logits
    b.expanded_local_pos, b.logits_indices, b.is_padding = local, index, padding[:1]
    driver.held.append(mapping)
    tables, slots = driver.runner.prepare_attn(b)
    assert slots.data_ptr() == t.slot_mappings.data_ptr() and slots.shape == (4, 1)
    assert slots[:, 0].tolist() == [page * 128 + pos % 128 for page in requested]
    assert t.slot_mappings[:, 1:].eq(-1).all()
    for i, table in enumerate(tables):
        assert table.data_ptr() == case.tables[i].data_ptr()
        assert table[0, :col+1].tolist() == t.pages[i][row, :col+1].tolist()
        assert table[0, col+1:].eq(-77).all()
    case.args = (b, mode, tables, slots, groups, cfg)
    driver.records.append(dict(position=pos, row=row, token=tokens[0].item(),
                               tables=[v[0, :col+1].tolist() for v in tables], slots=slots[:, 0].tolist(),
                               cleared_tail=4 * 2047, tables_reused=True))


def advance(driver, ref, case, banks, computed, pos, pages, previous):
    if not driver.records:
        connect(driver, case)
    publish(driver, case, computed, pos, pages)
    b, _, tables, _, _, cfg = case.args
    snapshot = [bank.raw.clone() for bank in banks]
    ref.preprocess_state(case.state, b, tables, cfg, computed)
    assert case.state._mamba_state_idx_gpu.tolist() == [0, 0, pos // 128, 0]
    assert case.state._mamba_src_col_gpu.tolist() == [-1, -1, 0, -1]
    for i, (bank, old, page) in enumerate(zip(banks, snapshot, pages, strict=True)):
        if previous:
            assert consume.digest(bank.raw[page]) == previous[i]["after"]
            assert torch.equal(bank.raw[:page], old[:page]) and torch.equal(bank.raw[page+1:], old[page+1:])
        else:
            assert torch.equal(bank.raw, old)
    return dict(position=pos, selected=pages, migrated=bool(previous))


def main(root, out):
    installed, zip_sha = receipt(root)
    driver = worker(root, installed)
    load_graph = replay.stage

    def sync_graph(folder):
        ops, align = load_graph(folder)
        for name in (replay.base.OP, replay.base.BUILDER, replay.HYBRID):
            assert (folder / name).read_bytes() == (installed / name).read_bytes()
        return ops, align

    def handoff(*args):
        return advance(driver, *args)

    with patch.object(replay, "stage", sync_graph), patch.object(move, "migrate", handoff):
        report = execute.dispatch(root / "live", out, "wide")
    assert len(driver.held) == len(driver.single.calls) == len(driver.gather.calls) == 2
    assert all(step["grid"] == [4, 2] for step in driver.gather.calls)
    assert len({v.data_ptr() for v in driver.held}) == 2 and all(v.tolist() == [2] for v in driver.held)
    prior = pack.read(ASCEND / "evidence" / ARCH / "wide.json")
    assert report["transfers"] == prior["transfers"] and report["target"] == prior["target"]
    for cur, old in zip(report["steps"], prior["steps"], strict=True):
        for now, accepted in zip(cur["groups"], old["groups"], strict=True):
            keys = ("gid", "layer", "page", "before", "conv", "readout", "history", "state", "after")
            assert all(now[k] == accepted[k] for k in keys)
    result = dict(arch=ARCH, records=driver.records, inputs=driver.single.calls, tables=driver.gather.calls,
                  zip_sha256=zip_sha, handoff=True, matching_consumers=True, npu=False)
    (out / "handoff.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))

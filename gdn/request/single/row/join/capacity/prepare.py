# SPDX-License-Identifier: Apache-2.0
"""Bind the patched worker and consume its block tables in a real single.run call."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import joined

torch = joined.src.torch
BLOCK = 128
MODEL_LEN = 32768
WIDTH = MODEL_LEN // BLOCK


def workers(root, req, cls):
    # Reuse the original source pins, module loader, and upstream super() binding.
    with patch.object(joined, "HERE", HERE):
        return joined.workers(root, req, cls)


def tables(cls, capacity):
    t = cls.__new__(cls)
    t.num_kv_cache_groups = 2
    t.cp_size = t.cp_interleave = 1
    t.cp_rank = 0
    t.has_sliding_window_groups = False
    t.sliding_window_reach = torch.zeros(2, dtype=torch.int32)
    t.dcp_sharded = torch.zeros(2, dtype=torch.bool)
    t.slot_mapping_enabled = torch.ones(2, dtype=torch.bool)
    t._triton_block_size = 1024
    t._block_table_window_size = 16  # next_power_of_2(ceil(1024 / 128) + 1)
    t.pages = [torch.arange(4 * WIDTH, dtype=torch.int32).view(4, WIDTH) + first
               for first in (37, 2049)]
    t.num_blocks = NS(gpu=torch.ones(2, 4, dtype=torch.int32))
    t.block_table_strides = torch.full((2,), WIDTH, dtype=torch.int64)
    t.block_sizes_tensor = torch.full((2,), BLOCK, dtype=torch.int32)
    t.input_block_tables = [torch.full_like(x, -77) for x in t.pages]

    def pointers(items):
        assert all(x.data_ptr() % 64 == 0 for x in items)
        return torch.tensor([x.data_ptr() for x in items], dtype=torch.uint64)

    t.block_table_ptrs = pointers(t.pages)
    t.input_block_table_ptrs = pointers(t.input_block_tables)
    t._num_dirty_rows = 3
    t.slot_mappings = torch.empty(2, capacity, dtype=torch.int32)
    t._slot_mapping_views = None
    return t


def _hash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def snapshot(trace):
    """Exclude all live tensor and batch references from the JSON result."""
    return {key: trace[key] for key in ("records", "launches")}


@contextmanager
def drive(req, module, candidate=True, capacity=2048):
    """Wrap one request. 'indices' is the live state-group column until the next batch."""
    from consume_slots import launch_log

    table, _, op = module
    worker = req.worker
    records, launches = [], []
    trace = dict(records=records, launches=launches)
    context = table.compute_slot_mappings.__globals__
    ops = {"_compute_slot_mappings_kernel": launch_log(op._compute_slot_mappings_kernel, launches, "window")}
    if candidate:
        ops["_gather_single_with_slots"] = launch_log(op._gather_single_with_slots, launches, "joined")

    def make(cls, buffers):
        runner = worker(cls, buffers)
        runner.max_num_tokens = capacity
        runner.vllm_config.scheduler_config.max_num_batched_tokens = capacity
        runner.input_buffers = buffers(4, capacity, runner.device)
        runner.vllm_config.model_config.max_model_len = MODEL_LEN
        original = runner.req_states.all_token_ids.gpu
        extended = torch.zeros((4, MODEL_LEN), dtype=original.dtype)
        extended[:, :original.shape[1]].copy_(original[:4])
        runner.req_states.all_token_ids.gpu = extended
        runner.block_tables = t = tables(table, capacity)

        def consume(b, source=None):
            # The request fixture binds its actual recurrent pages here. A
            # separate boundary fixture has two already-published source rows.
            if source is not None and not records:
                t.pages[1][:, 0].copy_(source[:, 0])
            row = int(b.idx_mapping_np[0])
            logical = int(b.positions[-1]) // BLOCK
            assert 0 <= logical < WIDTH and row == req.ROW
            n = logical + 1
            t.num_blocks.gpu[:, row] = n
            if logical:
                # Prefix reuse may leave holes before the current recurrent page.
                t.pages[1][row, :logical].zero_()
            dirty = t._num_dirty_rows
            targets = [x.clone() for x in t.input_block_tables]
            for expected, data in zip(targets, t.pages, strict=True):
                expected[0, :n] = data[row, :n]
                expected[1:dirty].zero_()
            before = [_hash(x) for x in t.pages]
            t.slot_mappings.fill_(-61)
            start = len(launches)
            gathered, view = runner.prepare_attn(b)
            events = launches[start:]
            fused = candidate and b.num_tokens == 1
            assert [l["name"] for l in events] == (["joined"] if fused else ["gather", "window"])
            if fused:
                assert events[0]["grid"] == [2, capacity // 512 + dirty - 1]
            assert view is t._get_slot_mapping_view(b.num_tokens)
            assert view.data_ptr() == t.slot_mappings.data_ptr()
            assert t._num_dirty_rows == 1 and len(gathered) == 2
            for group, (buf, value) in enumerate(zip(t.input_block_tables, gathered, strict=True)):
                assert value.data_ptr() == buf.data_ptr() and value.shape == (1, WIDTH)
                assert torch.equal(buf, targets[group]) and _hash(t.pages[group]) == before[group]
                pages = t.pages[group][row, b.positions // BLOCK]
                slots = pages * BLOCK + b.positions % BLOCK
                assert torch.equal(view[group], slots.int())
            assert (t.slot_mappings[:, b.num_tokens:] == -1).all()
            indices = gathered[1][:, logical]
            if source is not None:
                assert torch.equal(indices, source.index_select(0, b.idx_mapping.long())[:, 0])
            trace.update(indices=indices, batch=b, state_table=gathered[1])
            records.append(dict(row=row, position=int(b.positions[-1]), page=indices.item(), n=n,
                                last_slots=view[:, -1].tolist(), slots=_hash(t.slot_mappings),
                                tables=[_hash(x) for x in t.input_block_tables]))
            return indices

        runner.consume_attn = consume
        return runner

    upstream = table.gather_block_tables.__globals__
    key = "_gather_block_tables_kernel"
    gather = launch_log(upstream[key], launches, "gather")
    # Restore only the intercepted entries. Triton's interpreter adds helper
    # globals to the source module while compiling its first call.
    saved = {name: context[name] for name in ops}
    previous = upstream[key]
    with patch.object(req, "worker", make):
        try:
            context.update(ops)
            upstream[key] = gather
            yield trace
        finally:
            upstream[key] = previous
            context.update(saved)

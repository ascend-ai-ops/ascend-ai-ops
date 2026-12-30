# SPDX-License-Identifier: Apache-2.0
"""One active program and at most one tail program per KV group."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("capacity_fixture", HERE.parent / "prepare.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

joined, torch = base.joined, base.torch
BLOCK, MODEL_LEN, WIDTH = base.BLOCK, base.MODEL_LEN, base.WIDTH
tables, snapshot = base.tables, base.snapshot


def workers(root, req, cls):
    with patch.object(joined, "HERE", HERE):
        return joined.workers(root, req, cls)


def grid_width(capacity, dirty):
    return max(1, dirty) + int(capacity > 512)


class Launch:
    def __init__(self, kernel, tag, log):
        self.kernel, self.tag, self.log = kernel, tag, log

    def __getitem__(self, grid):
        def call(*args, **kwargs):
            signature = [[list(x.shape), str(x.dtype)] for x in args if isinstance(x, torch.Tensor)]
            event = dict(name=self.tag, grid=list(grid), signature=signature)
            if self.tag == "joined":
                assert len(args) == 12 and args[-1] == args[-2].shape[1]
                event.update(count_pitch=args[7], capacity=args[-1])
            self.log.append(event)
            return self.kernel[grid](*args, **kwargs)
        return call


@contextmanager
def observe(module, candidate, capacity):
    """Intercept only the launched functions. Keep interpreter-injected globals."""
    table, _, _ = module
    trace = dict(records=[], launches=[])
    gpu = table.gather_block_tables.__globals__
    plugin = table.compute_slot_mappings.__globals__
    sites = [(gpu, "_gather_block_tables_kernel", "gather"),
             (plugin, "_compute_slot_mappings_kernel", "window")]
    if candidate:
        sites.append((plugin, "_gather_single_with_slots", "joined"))
    saved = [(scope, key, scope[key]) for scope, key, _ in sites]
    try:
        for scope, key, tag in sites:
            scope[key] = Launch(scope[key], tag, trace["launches"])
        yield trace
    finally:
        for scope, key, value in saved:
            scope[key] = value


def bind(runner, table, capacity, candidate, trace):
    runner.block_tables = t = tables(table, capacity)

    def consume(batch, source=None):
        if source is not None and not trace["records"]:
            t.pages[1][:, 0].copy_(source[:, 0])
        row, pos = int(batch.idx_mapping_np[0]), int(batch.positions[-1])
        logical = pos // BLOCK
        assert 0 <= logical < WIDTH and batch.idx_mapping.tolist() == [row]
        n = logical + 1
        t.num_blocks.gpu[:, row] = n
        if logical:
            t.pages[1][row, :logical].zero_()
        dirty = t._num_dirty_rows
        previous = [x.clone() for x in t.input_block_tables]
        sources = [x.clone() for x in t.pages]
        t.slot_mappings.fill_(-61)
        start = len(trace["launches"])
        gathered, view = runner.prepare_attn(batch)
        events = trace["launches"][start:]
        if candidate and batch.num_tokens == 1:
            assert [e["name"] for e in events] == ["joined"]
            assert events[0]["grid"] == [2, grid_width(capacity, dirty)]
        else:
            assert [e["name"] for e in events] == ["gather", "window"]
        assert view is t._get_slot_mapping_view(batch.num_tokens)
        assert view.data_ptr() == t.slot_mappings.data_ptr() and t._num_dirty_rows == 1
        for group, dst in enumerate(t.input_block_tables):
            data = sources[group]
            assert torch.equal(data, t.pages[group])
            previous[group][0, :n] = data[row, :n]
            previous[group][1:dirty].zero_()
            assert torch.equal(dst, previous[group])
            assert gathered[group].data_ptr() == dst.data_ptr() and gathered[group].shape == (1, WIDTH)
            slots = data[row, batch.positions // BLOCK] * BLOCK + batch.positions % BLOCK
            assert torch.equal(view[group], slots.int())
        assert (t.slot_mappings[:, batch.num_tokens:] == -1).all()
        indices = gathered[1][:, logical]
        if source is not None:
            assert torch.equal(indices, source.index_select(0, batch.idx_mapping.long())[:, 0])
        trace.update(indices=indices, state_table=gathered[1], batch=batch)
        trace["records"].append(dict(row=row, position=pos, page=indices.item(), n=n,
                                     last_slots=view[:, -1].tolist(), slots=base._hash(t.slot_mappings),
                                     tables=[base._hash(x) for x in t.input_block_tables]))
        return indices

    runner.consume_attn = consume
    return t


@contextmanager
def drive(req, module, candidate=True, capacity=2048):
    """Match the capacity driver for a full single.run including its prefill."""
    worker = req.worker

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
        bind(runner, module[0], capacity, candidate, trace)
        return runner

    with observe(module, candidate, capacity) as trace, patch.object(req, "worker", make):
        yield trace

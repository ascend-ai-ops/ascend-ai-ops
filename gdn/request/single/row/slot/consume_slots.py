"""Switch active requests, then pass the published index into the two real attention consumers."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
os.environ["TRITON_INTERPRET"] = "1"
sys.path[:0] = [str(Path(sys.argv[1]).resolve() / "lib"), str(HERE.parents[1])]
import run as single
import source_slot
import torch

req = single.req


def tables(cls):
    t = cls.__new__(cls)
    t.num_kv_cache_groups = 2
    t.cp_size = t.cp_interleave = 1
    t.cp_rank = 0
    t.dcp_sharded = torch.zeros(2, dtype=torch.bool)
    t.has_sliding_window_groups = False
    t.sliding_window_reach = torch.zeros(2, dtype=torch.int32)
    t.slot_mapping_enabled = torch.tensor([True, False])
    t._triton_block_size = 1024
    t._block_table_window_size = 128
    # Two different groups. The recurrent group has one state page and no KV slot.
    t.pages = [torch.arange(64, dtype=torch.int32).view(4, 16) + 37,
               torch.arange(64, dtype=torch.int32).view(4, 16) + 201]
    t.num_blocks = NS(gpu=torch.tensor([[16]*4, [1]*4], dtype=torch.int32))
    t.block_table_strides = torch.full((2,), 16, dtype=torch.int64)
    t.block_sizes_tensor = torch.tensor([16, 128], dtype=torch.int32)
    t.input_block_tables = [torch.full_like(x, -77) for x in t.pages]
    def pointers(items):
        assert all(not x.data_ptr() % 64 for x in items)
        return torch.tensor([x.data_ptr() for x in items], dtype=torch.uint64)
    t.block_table_ptrs = pointers(t.pages)
    t.input_block_table_ptrs = pointers(t.input_block_tables)
    t._num_dirty_rows = 3
    t.slot_mappings = torch.empty(2, 512, dtype=torch.int32)
    t._slot_mapping_views = None
    return t


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def launch_log(kernel, records, name):
    class Launch:
        def __getitem__(self, grid):
            def submit(*args, **kw):
                records.append(dict(name=name, grid=list(grid),
                                    signature=[[list(t.shape), str(t.dtype)] for t in args if isinstance(t, torch.Tensor)]))
                return kernel[grid](*args, **kw)
            return submit
    return Launch()


@torch.no_grad()
def replay(cls, buffers, module, candidate):
    obj = req.worker(cls, buffers)
    pool = obj.req_states
    pool.req_id_to_index = {f"r{i}":i for i in range(4)}
    pool.prefill_len.gpu[:4].fill_(64)
    pool.prefill_len.gpu = pool.prefill_len.gpu[:4]
    pool.last_sampled_tokens = torch.arange(4, dtype=torch.int64).view(4, 1) + 8000
    pool.draft_tokens = torch.zeros((4, 0), dtype=torch.int32)
    table_cls, attend, operators = module
    obj.block_tables = t = tables(table_cls)
    context = table_cls.compute_slot_mappings.__globals__
    original = [digest(x) for x in t.pages]
    held, steps, submits = [], [], []
    calls = {"_compute_slot_mappings_kernel":launch_log(operators._compute_slot_mappings_kernel, submits, "window")}
    if candidate:
        calls["_one_slot_kernel"] = launch_log(operators._one_slot_kernel, submits, "direct")
    with patch.dict(context, calls):
        for row, prior in [(2,79), (0,64), (1,95), (2,80), (1,96)]:
            req.ROW = row
            pool.num_computed_tokens_np[row] = prior
            pool.num_computed_tokens.gpu[row] = prior
            pool.last_sampled_tokens[row,0] = 4000 + prior * 4 + row
            sched, batch, desc = req.batch(obj, prior)
            b = obj.prepare_inputs(sched, batch, desc, 0)
            assert b.idx_mapping.tolist() == [row] and b.idx_mapping is b.expanded_idx_mapping
            assert b.input_ids.item() == pool.last_sampled_tokens[row,0].item()
            assert b.positions.tolist() == [prior] and b.query_start_loc.tolist() == [0,1]
            assert b.num_tokens_after_padding == 1 and b.num_reqs_after_padding == 1
            t.slot_mappings.fill_(-61)
            gathered, view = attend(obj, b)
            assert view.shape == (2,1) and view.data_ptr() == t.slot_mappings.data_ptr()
            assert view is t._get_slot_mapping_view(1)
            assert torch.equal(gathered[0][0], t.pages[0][row])
            assert gathered[1][0,0] == t.pages[1][row,0] and (gathered[1][0,1:] == -77).all()
            for group in t.input_block_tables:
                assert not group[1:3].count_nonzero() and (group[3] == -77).all()
            page = int(t.pages[0][row, prior // 16])
            expected = page * 16 + prior % 16
            assert view[:,0].tolist() == [expected, -1] and (t.slot_mappings[:,1:] == -1).all()
            assert original == [digest(x) for x in t.pages]
            held.append((b, row))
            steps.append(dict(row=row, position=prior, token=b.input_ids.item(), page=page, slot=expected,
                              table=[digest(x) for x in t.input_block_tables], slots=digest(t.slot_mappings)))
    assert len({b.idx_mapping.data_ptr() for b,_ in held}) == len(held)
    assert all(b.idx_mapping.tolist() == [row] for b,row in held)
    assert len(submits) == len(steps) and all(s == submits[0] for s in submits)
    assert submits[0]["grid"] == ([2] if candidate else [2,2])
    return dict(steps=steps, launch=submits[0])


def main(folder, tmp):
    assert __debug__
    torch.set_num_threads(1)
    routing = single.dispatch.install(req)
    classes, buffers = single.variants(tmp)
    result = [replay(classes["single"], buffers, source_slot.load(tmp, flag), flag) for flag in (False, True)]
    assert result[0]["steps"] == result[1]["steps"]
    assert routing["calls"][:5] == routing["calls"][5:]
    report = dict(arch=platform.machine(), dispatch=routing, sources=source_slot.PIN,
                  original=result[0], candidate=result[1], device_runtime=False)
    (folder / "slots.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[2]), Path(tmp))

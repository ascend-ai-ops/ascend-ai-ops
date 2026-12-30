# SPDX-License-Identifier: Apache-2.0
"""Consume the gathered state row in the same 16-step feedback loop."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import joined
import consume_slots as slots
from consume_slots import torch, req, single


def run_request(cls, module, buffers, state, gate, flatten, candidate):
    table, _, op = module
    worker = req.worker
    records, launches = [], []
    context = table.compute_slot_mappings.__globals__
    ops = {"_compute_slot_mappings_kernel": slots.launch_log(op._compute_slot_mappings_kernel, launches, "window")}
    if candidate:
        ops["_gather_single_with_slots"] = slots.launch_log(op._gather_single_with_slots, launches, "joined")

    def make(*args):
        runner = worker(*args)
        runner.block_tables = t = slots.tables(table)

        def consume(b, source):
            if not records:
                # Reuse the original feedback run's physical state IDs.
                t.pages[1][:, 0].copy_(source[:, 0])
            t.slot_mappings.fill_(-61)
            start = len(launches)
            gathered, view = runner.prepare_attn(b)
            events = launches[start:]
            fused = candidate and bool(records)
            assert [l["name"] for l in events] == (["joined"] if fused else ["gather", "window"])
            assert view is t._get_slot_mapping_view(b.num_tokens)
            assert view.data_ptr() == t.slot_mappings.data_ptr()
            assert t._num_dirty_rows == 1 and len(gathered) == 2
            for buf, value in zip(t.input_block_tables, gathered, strict=True):
                assert value.data_ptr() == buf.data_ptr() and value.shape == (1, 16)
                assert not buf[1:3].count_nonzero() and (buf[3] == -77).all()
            assert torch.equal(gathered[0][0], t.pages[0][req.ROW])
            assert (gathered[1][0, 1:] == -77).all()
            positions = b.positions
            physical = t.pages[0][req.ROW, positions // 16] * 16 + positions % 16
            assert torch.equal(view[0], physical.int())
            assert (t.slot_mappings[0, b.num_tokens:] == -1).all()
            assert (t.slot_mappings[1] == -1).all()
            indices = gathered[1][:, 0]
            assert torch.equal(indices, source.index_select(0, b.idx_mapping.long())[:, 0])
            records.append(dict(page=indices.item(), slots=slots.digest(t.slot_mappings),
                                tables=[slots.digest(x) for x in t.input_block_tables]))
            return indices

        runner.consume_attn = consume
        return runner

    upstream = table.gather_block_tables.__globals__
    key = "_gather_block_tables_kernel"
    gather = slots.launch_log(upstream[key], launches, "gather")
    with patch.object(req, "worker", make), patch.dict(context, ops), patch.dict(upstream, {key:gather}):
        result = single.run(cls, buffers, state, gate, flatten, True)
    assert len(records) == 16 and len(launches) == (17 if candidate else 32)
    return dict(records=records, request=result, launches=[(e["name"], e["grid"]) for e in launches])


@torch.no_grad()
def main(root, out):
    assert __debug__
    torch.set_num_threads(1)
    routing = single.dispatch.install(req)
    classes, buffers = single.variants(root)
    implementations = joined.workers(root, req, classes["single"])
    state = req.modules(root / "io")["candidate"]
    meta = json.loads((req.GDN / "evidence" / req.ARCH / "ascendc.json").read_text())["live"]
    gate = req.build(req.GDN / "bridge" / req.ARCH, root, "live", meta)
    flatten = req.indexer()
    previous = slots.HERE / "evidence" / req.ARCH / "slots.json"
    expected = json.loads(previous.read_text())["candidate"]["steps"]
    variants = {}
    for label, (cls, module) in zip(("baseline", "candidate"), implementations, strict=True):
        candidate = label == "candidate"
        with patch.object(req, "ROW", 2):
            rotating = slots.replay(cls, buffers, module, candidate)
        assert rotating["steps"] == expected
        full = run_request(cls, module, buffers, state, gate, flatten, candidate)
        variants[label] = dict(rotating=rotating, **full)
    a, b = variants.values()
    assert a["request"] == b["request"] and a["records"] == b["records"]
    assert len(routing["calls"]) == 42
    dispatch = [{k:v for k,v in call.items() if k != "worker"} for call in routing["calls"]]
    assert dispatch[:21] == dispatch[21:]
    report = dict(arch=platform.machine(), sources={**joined.src.PIN, joined.NPU:joined.SHA},
                  prior_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
                  patch_sha256=hashlib.sha256((joined.HERE / "join.patch").read_bytes()).hexdigest(),
                  dispatch=routing, variants=variants, device_runtime=False)
    (out / "joined.json").write_text(json.dumps(report, indent=2) + "\n")
    print("attention submissions", len(a["launches"]), len(b["launches"]))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp), Path(sys.argv[2]))

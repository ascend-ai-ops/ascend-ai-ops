# SPDX-License-Identifier: Apache-2.0
"""Exercise the API feedback request and a larger offline cross-page batch."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import prepare
from prepare import joined, torch
from consume_slots import req, single


def boundary(cls, module, buffers, candidate):
    with patch.object(req, "ROW", 2), prepare.drive(req, module, candidate, 8192) as trace:
        runner = req.worker(cls, buffers)
        pool = runner.req_states
        pool.req_id_to_index = {f"r{i}":i for i in range(4)}
        pool.prefill_len.gpu[:4].fill_(64)
        pool.prefill_len.gpu = pool.prefill_len.gpu[:4]
        pool.last_sampled_tokens = torch.arange(4, dtype=torch.int64).view(4, 1) + 8000
        pool.draft_tokens = torch.zeros((4, 0), dtype=torch.int64)
        for row, pos in ((2, 127), (1, 127), (2, 128), (0, 64)):
            req.ROW = row
            pool.num_computed_tokens_np[row] = pos
            pool.num_computed_tokens.gpu[row] = pos
            b = runner.prepare_inputs(*req.batch(runner, pos), 0)
            assert b.idx_mapping.tolist() == [row] and b.positions.tolist() == [pos]
            indices = runner.consume_attn(b)
            assert indices.item() == 2049 + row * prepare.WIDTH + pos // 128
        assert len(trace["launches"]) == (4 if candidate else 8)
        assert [x["n"] for x in trace["records"]] == [1, 1, 2, 1]
        return prepare.snapshot(trace)


@torch.no_grad()
def main(root, out):
    assert __debug__
    torch.set_num_threads(1)
    routing = single.dispatch.install(req)
    classes, buffers = single.variants(root)
    implementations = prepare.workers(root, req, classes["single"])
    state = req.modules(root / "io")["candidate"]
    meta = json.loads((req.GDN / "evidence" / req.ARCH / "ascendc.json").read_text())["live"]
    gate = req.build(req.GDN / "bridge" / req.ARCH, root, "live", meta)
    flatten = req.indexer()
    variants = {}
    for label, (cls, module) in zip(("baseline", "candidate"), implementations, strict=True):
        candidate = label == "candidate"
        with prepare.drive(req, module, candidate, 2048) as api:
            result = single.run(cls, buffers, state, gate, flatten, True)
            assert len(api["records"]) == 16 and len(api["launches"]) == (17 if candidate else 32)
            assert all(step["page"] == 3 for step in api["records"])
            api = prepare.snapshot(api)
        offline = boundary(cls, module, buffers, candidate)
        variants[label] = dict(request=result, api=api, offline=offline)
    a, b = variants.values()
    assert a["request"] == b["request"]
    for mode in ("api", "offline"):
        assert a[mode]["records"] == b[mode]["records"]
    calls = [{k:v for k,v in call.items() if k != "worker"} for call in routing["calls"]]
    assert len(calls) == 40 and calls[:20] == calls[20:]
    report = dict(arch=platform.machine(), sources={**joined.src.PIN, joined.NPU:joined.SHA},
                  patch_sha256=hashlib.sha256((prepare.HERE / "join.patch").read_bytes()).hexdigest(),
                  block_sizes=[128, 128], widths=[prepare.WIDTH]*2, slot_mapping_enabled=[True, True],
                  capacities=dict(api=2048, offline=8192), dispatch=routing,
                  variants=variants, device_runtime=False)
    (out / "capacity.json").write_text(json.dumps(report, indent=2) + "\n")
    print("validated original and joined grids, full request and boundary", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[2]))

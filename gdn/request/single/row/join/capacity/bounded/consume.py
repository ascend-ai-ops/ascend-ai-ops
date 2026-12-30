# SPDX-License-Identifier: Apache-2.0
"""Replay only the changed prepare_attn calls from the archived request."""
import hashlib
import json
from math import prod
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace as NS

os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import prepare
from prepare import joined, torch

sys.path.insert(0, str(prepare.HERE.parents[5] / "lengths"))
from source import extract


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_prefill(t, record):
    # Same state pool as single/run.py. Restore the post-prefill destination
    # and verify both entire buffers before the first decode.
    source = torch.tensor([[2, 9], [0, 9], [3, 9], [1, 9]], dtype=torch.int32)
    assert (record["row"], record["position"], record["n"]) == (2, 63, 1)
    t.pages[1][:, 0].copy_(source[:, 0])
    for data, dst in zip(t.pages, t.input_block_tables, strict=True):
        dst[0, 0] = data[2, 0]
        dst[1:t._num_dirty_rows].zero_()
    t._num_dirty_rows = 1
    assert [prepare.base._hash(x) for x in t.input_block_tables] == record["tables"]
    return source


def replay(cls, module, mode, capacity, variants):
    runner = cls()
    runner.input_buffers = NS(use_upstream_inputs=False)
    runner.pcp_manager = None
    ref, old = (variants[k][mode] for k in ("baseline", "candidate"))
    assert ref["records"] == old["records"]
    skip = int(mode == "api")
    upstream, tiled = (x["launches"][skip * 2:] for x in (ref, old))
    steps = ref["records"][skip:]
    assert len(upstream) == 2 * len(steps) and len(steps) == (15 if skip else 4)
    with prepare.observe(module, True, capacity) as trace:
        t = prepare.bind(runner, module[0], capacity, True, trace)
        source = restore_prefill(t, ref["records"][0]) if skip else None
        for i, (record, before) in enumerate(zip(steps, tiled, strict=True)):
            row, pos = record["row"], record["position"]
            batch = NS(idx_mapping=torch.tensor([row]), idx_mapping_np=np.array([row], dtype=np.intp),
                       positions=torch.tensor([pos]), query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                       num_reqs=1, num_reqs_after_padding=1, num_tokens=1, num_tokens_after_padding=1,
                       has_prefill=False, num_draft_tokens=0)
            indices = runner.consume_attn(batch, source)
            assert trace["batch"] is batch and indices is trace["indices"]
            assert indices.data_ptr() == trace["state_table"][:, pos // prepare.BLOCK].data_ptr()
            assert trace["records"][-1] == record
            event = trace["launches"][-1]
            assert before["name"] == "joined" and event["signature"] == before["signature"]
            gather, window = upstream[i * 2:i * 2 + 2]
            assert [gather["name"], window["name"]] == ["gather", "window"]
            assert event["grid"] == [2, gather["grid"][1] + 1] and window["grid"] == [2, 2]
            assert prod(event["grid"]) < prod(before["grid"])
    totals = {}
    for label, calls in (("upstream", upstream), ("capacity", tiled), ("bounded", trace["launches"])):
        totals[label] = dict(submissions=len(calls), programs=sum(prod(e["grid"]) for e in calls))
    print(mode, totals, flush=True)
    return prepare.snapshot(trace), totals


@torch.no_grad()
def main(root, out):
    assert __debug__
    torch.set_num_threads(1)
    prior = prepare.HERE.parent / "evidence" / platform.machine() / "capacity.json"
    ref = json.loads(prior.read_text())
    assert ref["arch"] == platform.machine() and ref["slot_mapping_enabled"] == [True, True]
    assert ref["sources"] == {**joined.src.PIN, joined.NPU: joined.SHA}
    assert ref["patch_sha256"] == digest(prepare.HERE.parent / "join.patch")
    assert ref["block_sizes"] == [prepare.BLOCK] * 2 and ref["widths"] == [prepare.WIDTH] * 2
    assert ref["capacities"] == dict(api=2048, offline=8192)
    _, (cls, module) = prepare.workers(root, NS(extract=extract), object)
    candidate, totals = {}, {}
    for mode, size in ref["capacities"].items():
        candidate[mode], totals[mode] = replay(cls, module, mode, size, ref["variants"])
    report = dict(arch=platform.machine(), sources=ref["sources"], prior_sha256=digest(prior),
                  patch_sha256=digest(prepare.HERE / "join.patch"), capacities=ref["capacities"],
                  variants=dict(candidate=candidate), totals=totals, device_runtime=False)
    (out / "bounded.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))

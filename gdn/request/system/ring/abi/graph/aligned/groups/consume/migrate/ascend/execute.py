# SPDX-License-Identifier: Apache-2.0
"""Run only the active Ascend migration and its fixed-size transfer candidate."""
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import plugin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as migration
from run import consume, fixture, replay
from triton.runtime.interpreter import interpreter_builder as builder


class Probe:
    def __init__(self, fn, mode):
        self.fn, self.mode = fn, mode
        self.calls = []

    def __getitem__(self, grid):
        def invoke(*args, **kw):
            assert grid == (1, 6, 1) and args[4] == 256 and args[14] == 1
            pages = [3, 5, 7], [11, 13, 17]
            ptrs, strides = args[5].tolist(), args[6].tolist()
            assert strides == [2146304] * 6 and all(x % 32 == 0 for x in ptrs)
            counts, sizes, empty = Counter(), Counter(), Counter()
            read, write = builder.create_masked_load, builder.create_masked_store

            def record(addr, mask, direction):
                # Scalar reads are the descriptors and table lookups.
                if addr.data.size < 2:
                    assert direction == 0
                    return
                state = builder.grid_idx[1]
                temporal = state % 2
                key = (state, direction)
                active = addr.data.ravel()[mask.data.ravel().astype(bool)]
                if not active.size:
                    assert temporal and self.mode == "original" and addr.data.size == 8
                    empty[key] += 1
                    return
                width = (4 if self.mode == "wide" else 8) if temporal else 1
                length = 8192 if temporal and self.mode == "wide" else 1024
                start = ptrs[state] + pages[direction][state // 2] * strides[state] + sizes[key]
                assert active.size == length and int(active[0]) == start
                assert np.all(np.diff(active) == width)
                if direction:
                    assert counts[state, 0] == counts[key] + 1
                counts[key] += 1
                sizes[key] += active.size * width

            def load(addr, mask, *a, **kw):
                record(addr, mask, 0)
                return read(addr, mask, *a, **kw)

            def store(addr, value, mask, *a, **kw):
                record(addr, mask, 1)
                return write(addr, value, mask, *a, **kw)

            with patch.object(builder, "create_masked_load", load), patch.object(builder, "create_masked_store", store):
                result = self.fn[grid](*args, **kw)
            moved = bool(self.calls)
            for state in range(6):
                temporal = state % 2
                loops = (64 if self.mode == "wide" else 256) if temporal else 48
                for direction in (0, 1):
                    assert sizes[state, direction] == (2097152 if temporal else 49152) * moved
                    assert counts[state, direction] == loops * moved
                    assert empty[state, direction] == int(temporal and moved and self.mode == "original")
            self.calls.append(dict(moved=moved, reads=[counts[s, 0] for s in range(6)],
                                   writes=[counts[s, 1] for s in range(6)],
                                   bytes_per_direction=sum(sizes[s, 0] for s in range(6)), empty_ops=sum(empty.values())))
            return result
        return invoke


def dispatch(root, out, mode):
    original_bind = migration.bind
    selected = {}

    def configure(folder, ref):
        fn, ref._TEMPORAL_TILES, digest = plugin.stage(folder, replay.base.src, mode)
        ref.precopy_mamba_align_fused_kernel = selected["kernel"] = Probe(fn, mode)
        # Install the actual Ascend V2 eager bulk route. Its preprocess uses
        # the same decision kernel but must honor the plugin's KV branches.
        tree = ast.parse(plugin.source(folder, plugin.HYBRID))
        select = fixture.dispatch._select
        cls, = select(tree, "AscendMambaHybridModelState")
        noop, = [n for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "_PREPROCESS_BLOCK_SIZE"]
        ref.has_kv_transfer_group = lambda: False
        fixture.req.extract(plugin.HYBRID, [noop, *select(cls, "_finish_previous_layerwise_mamba_copy",
                            "_prepare_layerwise_mamba_copy", "preprocess_state")], vars(ref))
        return dict(name=mode, revision=plugin.REV, blobs=plugin.BLOBS, kernel_sha256=digest,
                    connector=False, tiles=ref._TEMPORAL_TILES)

    def bind(ref, case, banks):
        computed = original_bind(ref, case, banks)
        obj = case.state
        obj._mamba_spec = NS(block_size=case.ctx.block_size)
        obj._layerwise_mamba_copy = obj._pending_bulk_copy = None
        for name in ("_finish_previous_layerwise_mamba_copy", "_prepare_layerwise_mamba_copy"):
            setattr(obj, name, MethodType(getattr(ref, name), obj))
        return computed

    with patch.object(migration, "bind", bind):
        migration.main(root, out, configure)
    path = out / "migrate.json"
    report = json.loads(path.read_bytes())
    assert report["all_steps_match"] and report["target"]["tiles"] == 1
    report["transfers"] = selected["kernel"].calls
    assert len(report["transfers"]) == 2
    (out / (mode + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    path.unlink()
    return report


def main(work, out):
    reports = [dispatch(work / label, out, label) for label in ("original", "wide")]
    for field in ("prior", "vllm", "steps", "decision", "precopy"):
        assert reports[0][field] == reports[1][field], field
    for report in reports:
        assert report["transfers"][1]["bytes_per_direction"] == 3 * 2146304


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        main(Path(work), Path(sys.argv[1]))

"""Run the patched full batch builder and compare it directly to lengths-only."""
import ast
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from consume import exercise, measure, runner, schedule
from source import RUNNER, extract, prepare
import _gdn_graph
import torch


def extend(root, base):
    subprocess.run(["git", "apply", HERE / "graph.patch"], cwd=root, check=True)
    tree = ast.parse((root / RUNNER).read_text())
    imports = [f for f in tree.body if isinstance(f, ast.Try) and "_gdn_graph" in ast.unparse(f)]
    cls, = [f for f in tree.body if getattr(f, "name", None) == "NPUModelRunner"]
    method, = [f for f in cls.body if getattr(f, "name", None) == "_prepare_inputs_impl"]
    assert len(imports) == 1
    env = base._prepare_inputs_impl.__globals__.copy()
    extract(root / RUNNER, imports + [method], env)
    return type("Graph", (base,), {method.name: env[method.name]})


def consume(cls, buffers, optimized):
    obj = runner(cls, buffers)
    env = obj._prepare_inputs_impl.__globals__
    original_copy = env["async_copy_to_gpu"]
    transfers, native, receipts = [], [], []

    def observe(array, out=None, device=None):
        result = original_copy(array, out, device)
        if out is obj.input_buffers.query_start_loc:
            assert array.dtype == np.int32 and len(array) == obj.max_num_reqs + 2
            assert np.array_equal(array, result.numpy())
            transfers.append((array, array.copy()))
        return result

    def offsets(*args):
        value = _gdn_graph.query_start_loc(*args)
        assert value is not None
        native.append(value)
        return value

    with patch.dict(env, async_copy_to_gpu=observe, _graph_query_start_loc=offsets):
        receipts = exercise(obj, native=True)
        assert len(native) == int(optimized) and len(transfers) == 3
        # Exactly one remaining prompt token despite a decode-eligible graph.
        # Its input must still come from the prompt buffer.
        obj.vllm_config.scheduler_config.async_scheduling = False
        pool = obj.req_states
        pool.num_computed_tokens_np[19] = 63
        pool.num_computed_tokens.gpu.copy_(torch.from_numpy(pool.num_computed_tokens_np))
        request = schedule(obj, [3, 19], [1, 1], 4)
        request[1].decode_graph_eligible = True
        assert request[1].has_prefill
        batch = obj._prepare_inputs_impl(*request)
        assert batch.input_ids[1] == pool.all_token_ids.gpu[19, 63] and batch.attn_state == "DecodeOnly"
        assert len(native) == int(optimized)
    if optimized:
        assert native[0] is transfers[1][0]
    for live, prev in transfers:
        assert np.array_equal(live, prev)
    assert len(transfers) == 4
    assert transfers[1][0].tolist() == list(range(5)) + [2] * 61
    return dict(receipts=receipts, full_buffers=[hashlib.sha256(t.tobytes()).hexdigest() for t, _ in transfers],
                native_calls=len(native), prompt_tail_input=int(batch.input_ids[1]))


def main(output):
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runners, buffers = prepare(root)
        base = runners["candidate"]
        graph = extend(root, base)
        a, b = consume(base, buffers, False), consume(graph, buffers, True)
        assert dict(a, native_calls=1) == b
        print(b, flush=True)
        timing = measure({"original": base, "candidate": graph}, buffers)
        report = dict(arch=platform.machine(), baseline="lengths", candidate="lengths+graph",
                      original=a, optimized=b, timing=timing)
        print(timing, flush=True)
        output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

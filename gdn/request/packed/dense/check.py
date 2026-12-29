# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
from load_dense import producers, source, HERE
import run
import torch


def prepare(prod, qkvz, ba, _):
    if len(ba) == 1 or not hasattr(prod, "context"):
        return run_original(prod, qkvz, ba, False)
    with patch.object(prod.context, "capturing", True):
        old = prod(qkvz, ba)
        assert prod.last["op"] == "ascend_fused_gdn_prepare" and not old[-1].count_nonzero()
    calls = []
    def capture(*args, **kwargs):
        calls.append([t.data_ptr() for t in args if isinstance(t, torch.Tensor)])
    with patch.object(prod.kernel, "pre_run_hooks", [capture]):
        result = prod(qkvz, ba)
    qkv, z, b, a, core = result
    assert calls == [[t.data_ptr() for t in (qkv, b, a, qkvz, ba)]]
    assert core.data_ptr() not in calls[0] and prod.last["op"] is None
    assert all(torch.equal(left, right) for left, right in zip(result[:-1], old[:-1]))
    assert qkv.stride() == (8192, 1) and qkv.data_ptr() != qkvz.data_ptr()
    assert z.data_ptr() == qkvz.data_ptr() + 16384 and z.stride() == (12288, 128, 1)
    assert core.shape == (64, 32, 128) and core.is_contiguous() and core.dtype == torch.bfloat16
    core.fill_(float("nan"))
    return result, dict(route="dense", qkv_stride=qkv.stride(), z_stride=z.stride(),
                        qkv_copy_bytes=qkv.nbytes, poisoned=core.numel(), capture_fallback=True)


run_original = run.prepare


@torch.no_grad()
def main(folder, root):
    assert __debug__
    torch.set_num_threads(1)
    orig, test = producers(root)
    gate_info = json.loads((run.GDN / "evidence" / run.ARCH / "ascendc.json").read_text())["live"]
    gate = run.build(run.GDN / "bridge" / run.ARCH, root, "live", gate_info)
    stages = run.consumer.module(root, False), run.normalizer(root), gate, run.conv.build(root), run.splitters(root)
    with patch.object(run, "prepare", prepare):
        left, a = run.pipeline(orig, False, *stages)
        right, b = run.pipeline(test, False, *stages)
    assert a == b and right[0]["poisoned"] == 262144
    assert left[0]["qkv_copy_bytes"] == right[0]["qkv_copy_bytes"] == 1048576
    assert left[1] == right[1]
    report = dict(arch=run.ARCH, ascend=source.REV, triton=source.triton.__version__,
                  original=left, candidate=right, activations=a, avoided_zero_bytes=524288)
    (folder / "dense.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]), Path(tmp))

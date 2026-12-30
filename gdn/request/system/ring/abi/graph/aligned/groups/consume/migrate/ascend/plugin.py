# SPDX-License-Identifier: Apache-2.0
"""Resolve the pinned Ascend override and select it in a CPU-only environment."""
import ast
from hashlib import sha1, sha256
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REV = "5275f4bf77327d27259ec55a613039cce1b95772"
KERNEL = "vllm_ascend/ops/triton/mamba/precopy.py"
REGISTRATION = "vllm_ascend/triton_kernel_overrides.py"
POLICY = "vllm_ascend/patch/worker/patch_mamba_utils.py"
HYBRID = "vllm_ascend/worker/v2/model_states/mamba_hybrid.py"
BLOBS = {
    KERNEL: "00ce2f35798b10b9cc6e9b832ab0ec542af46aa1",
    REGISTRATION: "844b30ebd7a0b8e43a97bfaf7976dfd225d51a78",
    POLICY: "9b7dc27cac529c50b20436cf0b98af05870d2094",
    HYBRID: "242ab6224f8b4289a68de42f1f8d05052806f811",
}
NAME = "precopy_mamba_align_fused_kernel"


def source(root, name):
    path = root / name
    if not path.exists():
        url = f"https://raw.githubusercontent.com/vllm-project/vllm-ascend/{REV}/{name}"
        data = subprocess.check_output(["curl", "-q", "-fsS", "--retry", "2", "--max-time", "35", url])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    raw = path.read_bytes()
    assert sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == BLOBS[name]
    return raw.decode()


def stage(root, src, mode):
    assert mode in ("original", "wide", "disabled") and src.ASCEND == REV
    registry = source(root, REGISTRATION)
    assert f"from vllm_ascend.ops.triton.mamba.precopy import {NAME}" in registry
    assert f'"vllm.v1.worker.mamba_utils.{NAME}": {NAME},' in registry
    tree = ast.parse(source(root, POLICY))
    tiles, = [n.value.value for n in tree.body if isinstance(n, ast.Assign)
              and ast.unparse(n.targets[0]) == "mamba_utils._TEMPORAL_TILES"]
    assert tiles == 1
    source(root, KERNEL)
    if mode != "original":
        subprocess.run(["git", "apply", "--whitespace=error", HERE / "wide.patch"], cwd=root, check=True)
    name = "_gdn_precopy_" + mode
    with patch.dict(os.environ, VLLM_ASCEND_GDN_WIDE_PRECOPY=str(int(mode == "wide"))), patch.dict(
            sys.modules, {"vllm.triton_utils": NS(tl=src.tl, triton=src.triton)}):
        module = src._module(name, root / KERNEL)
    return getattr(module, NAME), tiles, sha256((root / KERNEL).read_bytes()).hexdigest()

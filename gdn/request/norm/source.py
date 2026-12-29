# SPDX-License-Identifier: Apache-2.0
"""Load the pinned Ascend RMSNormGated wrapper and Triton kernel on a CPU runner."""

import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
REPO = "vllm-project/vllm-ascend"
REV = "5275f4bf77327d27259ec55a613039cce1b95772"
LAYER = "vllm_ascend/ops/layernorm.py"
KERNEL = "vllm_ascend/ops/triton/layernorm_gated.py"
ORIGINAL = {
    LAYER: "ce2be4302c081a5cb67cd1f1fe7f126e2bec68a81ec97da5a40304a6b564f3fc",
    KERNEL: "2ca1f4a34ad78fc64a86adce08ab3c80b98ea40044ed719fee0b1791b416225b",
}
CANDIDATE = {
    LAYER: "c4b45ce60484ae1f0875dbad9ea0ec3f9cf7a718593cdba450821ddb480ed734",
    KERNEL: "680b212a22952f366a47192188fd022e9ed93bc9108434b89e7cb1ec366596ea",
}


def _checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected RMSNormGated source at {path}")
    return data


def _prepare(root):
    original = root / "norm_original"
    candidate = root / "norm_candidate"
    for name, digest in ORIGINAL.items():
        src = original / name
        if not src.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/{REPO}/{REV}/{name}"
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
            src.write_bytes(data)
        dst = candidate / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_checked(src, digest))
    subprocess.run(["git", "apply", HERE / "triton.patch"], cwd=candidate, check=True)
    for name, digest in CANDIDATE.items():
        _checked(candidate / name, digest)
    return {"original": original, "candidate": candidate}


class _GatedBase(torch.nn.Module):
    # Bypass vLLM CustomOp registration. The Ascend constructor creates its own
    # weight, bias, group size and epsilon, but inherits the activation string.
    def __init__(self, *args, activation, **kwargs):
        super().__init__()
        self.activation = activation


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pair(label, folder):
    imports = {
        "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton),
        "vllm.config": SimpleNamespace(get_current_vllm_config=None),
        "vllm.model_executor.layers.layernorm": SimpleNamespace(
            GemmaRMSNorm=torch.nn.Module, RMSNorm=torch.nn.Module, RMSNormGated=_GatedBase
        ),
        "vllm_ascend.device.device_op": SimpleNamespace(DeviceOperator=None),
        "vllm_ascend.utils": SimpleNamespace(enable_custom_op=None, vllm_version_is=None),
    }
    with patch.dict(sys.modules, imports):
        kernel = _load(f"_norm_kernel_{label}", folder / KERNEL)
        sys.modules["vllm_ascend.ops.triton.layernorm_gated"] = kernel
        layer = _load(f"_norm_layer_{label}", folder / LAYER)
        obj = layer.AscendRMSNormGated(
            128, eps=1e-6, group_size=None, norm_before_gate=True,
            device=torch.device("cpu"), dtype=torch.bfloat16, activation="silu",
        )
    # A fixture can supply a plain tensor without replacing a registered Parameter.
    weight = obj.weight.detach()
    del obj.weight
    obj.weight = weight
    return obj, kernel


def variants(root: Path):
    """Select TRITON_INTERPRET before import. Call forward_oot under torch.no_grad()."""
    return {label: _pair(label, folder) for label, folder in _prepare(root).items()}

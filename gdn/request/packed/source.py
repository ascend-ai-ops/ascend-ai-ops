# SPDX-License-Identifier: Apache-2.0
"""Replay the pinned projection split through the actual GDN core call boundary."""

import ast
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Generic, TypeVar
from unittest.mock import patch

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
REV = "5275f4bf77327d27259ec55a613039cce1b95772"
VLLM = "82b186332050086d6d5abc711168eef352d83d9a"
FLA = "56d1c7cbdb2813baad733545493803deb24afeca"
GDN = "vllm_ascend/attention/gdn.py"
PREPARE = "vllm_ascend/ops/triton/fla/fused_gdn_prepare.py"
VIEW = "vllm_ascend/ops/triton/fla/gdn_prepare_view.py"
QWEN = "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
ORIGINAL = {
    GDN: "1eb17a21e46ed74c1dbbd54f5444b3a25131d79deb204b6cb4693e8a680c5caf",
    PREPARE: "b136398c324fece94919d64873c4741cf1ab67714cbdbc375d91eef5e0b613f2",
    QWEN: "142f133c51f6f96b5d79fbd18fe7200125410bfbaae7fb010ea13d5bb3241bd8",
}
CANDIDATE = {
    GDN: "266858df2e8cbc0de724050ebb84aaae46b17357e43217f2e97791b979f84841",
    VIEW: "b065b3905ce77f467359dd5202ce5f6654941309b75e0e122c20fa92fb9a6dac",
}


def _checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected GDN source at {path}")
    return data


def _prepare(root):
    original, candidate = root / "packed_original", root / "packed_candidate"
    for name, digest in ORIGINAL.items():
        path = original / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            repo = f"vllm/{VLLM}" if name == QWEN else f"vllm-ascend/{REV}"
            url = f"https://raw.githubusercontent.com/vllm-project/{repo}/{name}"
            path.write_bytes(subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url]))
        _checked(path, digest)
    if not (candidate / VIEW).exists():
        (candidate / GDN).parent.mkdir(parents=True, exist_ok=True)
        (candidate / GDN).write_bytes((original / GDN).read_bytes())
        subprocess.run(["git", "apply", HERE / "view.patch"], cwd=candidate, check=True)
    for name, digest in CANDIDATE.items():
        _checked(candidate / name, digest)
    return original, candidate


_Key = TypeVar("_Key")


class _NoWarmup(Generic[_Key]):
    # Production GdnPrepareKernel.__call__ selects its normal runtime launch.
    _warming = False


class _Torch:
    """Keep custom-op hooks local to one producer, including in the fallback."""

    def __init__(self):
        self.npu = NS(is_current_stream_capturing=lambda: False)
        self.ops = NS(vllm=NS())

    def __getattr__(self, name):
        return getattr(torch, name)


def _load(name, path, facade, last):
    def register(*, op_name, op_func, mutates_args, dispatch_key, fake_impl):
        assert not mutates_args and dispatch_key == "PrivateUse1"

        def invoke(*args):
            last["op"] = op_name
            return op_func(*args)

        setattr(facade.ops.vllm, op_name, invoke)

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    imports = {
        name: module,
        "vllm.triton_utils": NS(tl=tl, triton=triton),
        "vllm.utils.torch_utils": NS(direct_register_custom_op=register),
        "vllm.model_executor.warmup.jit_warmup_triton_helper": NS(TritonWarmupTensor=None),
        "vllm_ascend.ops.triton.ascend_jit_warmup": NS(AscendTritonJitKernel=_NoWarmup),
    }
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(module)
    module.torch = facade
    return module


def _method(tree, cls, name):
    owner, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    method, = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return method


def _producer(original, candidate):
    last = {}
    facade = _Torch()
    tag = "candidate" if candidate else "original"
    baseline = _load("_packed_base_" + tag, original / PREPARE, facade, last)
    source = (candidate or original) / GDN
    tree = ast.parse(source.read_bytes())
    view = None
    modes = {}
    if candidate:
        view = _load("_packed_view", candidate / VIEW, facade, last)
        # Exercise the actual import gate without changing the runner environment.
        gate, = [n for n in tree.body if isinstance(n, ast.If) and "VLLM_ASCEND_GDN_STRIDED_FLA_REV" in ast.unparse(n.test)]
        for enabled in (False, True):
            env = {"VLLM_ASCEND_GDN_STRIDED_FLA_REV": FLA} if enabled else {}
            namespace = {"os": NS(environ=env)}
            with patch.dict(sys.modules, {"vllm_ascend.ops.triton.fla": NS(gdn_prepare_view=view)}):
                exec(compile(ast.Module(body=[gate], type_ignores=[]), str(source), "exec"), namespace)
            modes[enabled] = namespace["_gdn_view"]
        assert modes[False] is None and modes[True] is view

    # Keep forward intact up to and including the custom op. Replace its device
    # body with an observer, leaving the actual inputs available to the caller.
    cls = "AscendGatedDeltaNetAttention"
    forward = _method(tree, cls, "forward")
    end, = [i for i, n in enumerate(forward.body)
            if isinstance(n, ast.If) and ast.unparse(n.test) == "packed_qkvz is not None"]
    forward.body = forward.body[:end + 1]
    split = _method(tree, cls, "_split_ba_for_tp")
    qwen = _method(ast.parse((original / QWEN).read_bytes()), "QwenGatedDeltaNetAttention", "split_ba")
    context = NS(cudagraph_runtime_mode=NS(name="NONE"), capturing=False)
    scope = dict(torch=facade, get_forward_context=lambda: context, get_pcp_group=lambda: NS(world_size=1),
                 supports_gdn_prepare=baseline.supports_gdn_prepare, fla_fused_gdn_prepare=baseline.fused_gdn_prepare)
    for path, body in ((source, [forward, split]), (original / QWEN, [qwen])):
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    layer = type("Layer", (), {name: scope[name] for name in ("forward", "_split_ba_for_tp", "split_ba")})()
    layer.__dict__.update(prefix="linear_attn", out_proj=NS(), tp_size=1, num_spec=0, num_k_heads=16,
                          num_v_heads=32, head_k_dim=128, head_v_dim=128, key_dim=2048, value_dim=4096,
                          conv_kernel_size=4, conv1d=NS(bias=None), gqa_interleaved_layout=False,
                          disable_tp_for_ba_proj=False)

    @torch.no_grad()
    def produce(qkvz, ba, enabled=True):
        n = qkvz.shape[0]
        if n not in (1, 64) or qkvz.shape != (n, 12288) or ba.shape != (n, 64):
            raise ValueError("expected 1 or 64 projection rows for Qwen3.5-4B TP1")
        scope["_gdn_view"] = modes.get(enabled)
        last.clear()
        last.update(tokens=n, op=None, enabled=scope["_gdn_view"] is not None)
        metadata = NS(num_actual_tokens=n, num_prefills=int(n > 1), num_prefill_tokens=n if n > 1 else 0,
                      num_decodes=int(n == 1), num_decode_tokens=int(n == 1), num_spec_decodes=0,
                      num_spec_decode_tokens=0, checkpoint=None, non_spec_prefill_metadata=NS() if n > 1 else None,
                      non_spec_query_start_loc=torch.tensor([0, n], dtype=torch.int32))
        context.attn_metadata = {layer.prefix: metadata}
        calls = []

        def capture(qkv, b, a, z, core, prefix, is_prefill):
            assert prefix == layer.prefix and not is_prefill
            calls.append((qkv, z, b, a, core))

        facade.ops.vllm.qwen_gdn_attention_core_norm_with_output = capture
        layer.in_proj_qkvz = lambda _: (qkvz, None)
        layer.in_proj_ba = lambda _: (ba, None)
        try:
            # Only shape, device and dtype are needed before the supplied projections.
            layer.forward(qkvz[:, :2560])
        finally:
            del layer.in_proj_qkvz, layer.in_proj_ba, facade.ops.vllm.qwen_gdn_attention_core_norm_with_output
        result, = calls
        last["route"] = last["op"] or "single_split"
        return result

    produce.kernel = view._prepare_ba_core_kernel if view else baseline.fused_gdn_prepare_kernel
    produce.module = view or baseline
    produce.baseline = baseline
    produce.last = last
    return produce


def variants(root: Path):
    """Choose TRITON_INTERPRET before import. Both producers return QKV, Z, B, A and core."""
    original, candidate = _prepare(root)
    return {"original": _producer(original, None), "candidate": _producer(original, candidate)}

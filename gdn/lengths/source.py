"""Pin the runner, its actual batch classes, attention-state consumer and input kernels."""
import ast
import __future__
from enum import StrEnum
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
ASCEND = json.loads((HERE.parent / "sources.json").read_text())["vllm"]
VLLM = "82b186332050086d6d5abc711168eef352d83d9a"
RUNNER = "vllm_ascend/worker/v2/model_runner.py"
ATTN = "vllm_ascend/worker/v2/attn_utils.py"
BATCH = "vllm_ascend/worker/v2/input_batch.py"
GPU = "vllm/v1/worker/gpu/input_batch.py"
PIN = {
    RUNNER: "0cf772339fc737b500f96d729281b43377960ace28d969b58c0d8e0d96856474",
    ATTN: "9c1f25fad39ba64dc8583c95875796760b9f84ace8bce6b0703ff3b2bba4ce2c",
    BATCH: "22acce422d73755638f3069fcacfe1879cfd58a6fb889b6051209832e37b31b9",
    GPU: "90201f14c0f538f470c20f003797406137d99386322a3abda11ed7bb9c22e4c3",
}


def fetch(root):
    for path, sha in PIN.items():
        slug = "vllm-project/vllm/" + VLLM if path == GPU else ASCEND["repo"] + "/" + ASCEND["rev"]
        src = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3",
                                       f"https://raw.githubusercontent.com/{slug}/{path}"])
        if hashlib.sha256(src).hexdigest() != sha:
            raise ValueError(path)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(src)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# The attention-state enum is used as a set of identities only.
class STATE(StrEnum):
    PrefillNoCache = "PrefillNoCache"
    DecodeOnly = "DecodeOnly"
    ChunkedPrefill = "ChunkedPrefill"
    PrefillCacheHit = "PrefillCacheHit"


MODE = NS(FULL="full", NONE="none")


def copy_cpu(a, out=None, device=None):
    view = torch.from_numpy(a)
    return out.copy_(view) if out is not None else view.clone()


def extract(path, nodes, env):
    # Run original function bodies with NPU-only imports and annotations removed
    # from the dependency graph. No edits to their dispatch or data flow.
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec",
                   flags=__future__.annotations.compiler_flag)
    exec(code, env)


def prepare(root):
    fetch(root)
    stubs = {
        "vllm.triton_utils": NS(tl=tl, triton=triton),
        "vllm.utils": NS(random_uuid=None),
        "vllm.utils.math_utils": NS(cdiv=triton.cdiv),
        "vllm.model_executor.layers.mamba.checkpoint": NS(align_mamba_prefill_checkpoints=lambda x, r: None),
        "vllm.v1.core.sched.output": NS(SchedulerOutput=NS),
        "vllm_ascend.attention.attention_v1": NS(AscendAttentionState=STATE),
        "vllm_ascend.ops.rotary_embedding": NS(update_cos_sin=lambda x: None),
        "vllm_ascend.utils": NS(vllm_version_is=None),
    }
    with patch.dict(sys.modules, stubs):
        gpu = load("vllm.v1.worker.gpu.input_batch", root / GPU)
        ascend = load("ascend_batch", root / BATCH)
    common = dict(np=np, torch=torch, CUDAGraphMode=MODE, AscendAttentionState=STATE,
                  AscendInputBatch=ascend.AscendInputBatch, async_copy_to_gpu=copy_cpu,
                  update_cos_sin=stubs["vllm_ascend.ops.rotary_embedding"].update_cos_sin,
                  mamba_prefill_checkpoint_fields=ascend.mamba_prefill_checkpoint_fields,
                  prepare_pos_seq_lens=gpu.prepare_pos_seq_lens, prepare_prefill_inputs=gpu.prepare_prefill_inputs,
                  combine_sampled_and_draft_tokens=gpu.combine_sampled_and_draft_tokens)
    attn = ast.parse((root / ATTN).read_text())
    extract(root / ATTN, [f for f in attn.body if getattr(f, "name", None) == "build_attn_state"], common)
    wanted = {"_prepare_inputs_impl", "prepare_padding_mask", "_update_seq_lens_cpu", "_pad_query_start_loc_for_fia"}
    result = {}
    for name in ("original", "candidate"):
        if name == "candidate":
            subprocess.run(["git", "apply", HERE / "lengths.patch"], cwd=root, check=True)
        tree = ast.parse((root / RUNNER).read_text())
        cls, = [f for f in tree.body if getattr(f, "name", None) == "NPUModelRunner"]
        methods = [f for f in cls.body if getattr(f, "name", None) in wanted]
        assert len(methods) == len(wanted)
        imports = [f for f in tree.body if isinstance(f, ast.Try) and "_gdn_lengths" in ast.unparse(f)]
        assert len(imports) == int(name == "candidate")
        env = common.copy()
        extract(root / RUNNER, imports + methods, env)
        result[name] = type("Runner", (), {k: env[k] for k in wanted})
    return result, ascend.AscendInputBuffers

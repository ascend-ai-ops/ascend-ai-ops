# SPDX-License-Identifier: Apache-2.0
"""Load the pinned V2 attention handoff and both down-stream Triton launches."""

import ast
from functools import cache
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("TRITON_INTERPRET", "1")
import torch
import triton
import triton.language as tl


ASCEND = "5275f4bf77327d27259ec55a613039cce1b95772"
VLLM = "82b186332050086d6d5abc711168eef352d83d9a"
TABLE = "vllm_ascend/worker/v2/block_table.py"
OP = "vllm_ascend/ops/triton/block_table/compute_slot_mappings.py"
GPU = "vllm/v1/worker/gpu/block_table.py"
BUFFER = "vllm/v1/worker/gpu/buffer_utils.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
PIN = {
    TABLE: "8d59c20d2627e6549f20761da07e6888bd9eb25de2e2d45aa3d40fa69ff0e73e",
    OP: "95e846275c4327aa553a77119f426cc0ff4b66b5097180fd81964994616bae91",
    GPU: "1bd28292bda5373e759f5ca05e143d52349be08d6449abaef5305e33a51a9026",
    BUFFER: "fe4b47b28a8bd9de8c1e3e0b9ec8d061419b2775a765350db464803ae2cda6e0",
    RUNNER: "9c059158c9af8c206bb36371ead657ca978f3f891befcf3b1dee6e98d4a45be1",
}


@cache
def _fetch(path):
    repo = f"vllm-ascend/{ASCEND}" if path.startswith("vllm_ascend/") else f"vllm/{VLLM}"
    url = f"https://raw.githubusercontent.com/vllm-project/{repo}/{path}"
    data = subprocess.check_output(["curl", "-fsS", "--max-time", "45", "--retry", "3", url])
    if hashlib.sha256(data).hexdigest() != PIN[path]:
        raise ValueError(f"unexpected source at {path}")
    return data


def _select(body, name):
    node, = [n for n in body if getattr(n, "name", None) == name]
    return node


def _definitions(path, namespace, *names):
    body = ast.parse(path.read_bytes()).body
    nodes = []
    for name in names:
        owner, _, method = name.partition(".")
        node = _select(body, owner)
        if method:
            node = _select(node.body, method)
        nodes.append(node)
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec")
    exec(code, namespace)


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load(root: Path, candidate: bool):
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="slot-", dir=root.resolve()))
    for name in PIN:
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_fetch(name))
    if candidate:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CEILING_DIRECTORIES=str(work.parent), GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_CONFIG_NOSYSTEM="1")
        delta = Path(__file__).resolve().with_name("slot.patch")
        subprocess.run(["git", "apply", delta], cwd=work, env=env, check=True)
        if any(hashlib.sha256((work / path).read_bytes()).hexdigest() == PIN[path] for path in (TABLE, OP)):
            raise ValueError("slot patch did not update both Ascend modules")

    gpu = ModuleType("vllm.v1.worker.gpu.block_table")
    gpu.__dict__.update(torch=torch, tl=tl, triton=triton, InputBatch=object)
    imports = {
        gpu.__name__: gpu,
        "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton),
        "vllm.v1.attention.backends.utils": SimpleNamespace(PAD_SLOT_ID=-1),
    }
    with patch.dict(sys.modules, imports), patch.dict(os.environ, VLLM_ASCEND_SINGLE_SLOT=str(int(candidate))):
        _definitions(work / BUFFER, vars(gpu), "_load_ptr")
        _definitions(work / GPU, vars(gpu), "_gather_block_tables_kernel", "BlockTables.gather_block_tables")
        gpu.BlockTables = type("BlockTables", (), {"gather_block_tables": gpu.gather_block_tables})
        _definitions(work / RUNNER, vars(gpu), "GPUModelRunner.prepare_attn")
        op = _module(OP[:-3].replace("/", "."), work / OP)
        table = _module(TABLE[:-3].replace("/", "."), work / TABLE)
    return table.AscendBlockTables, gpu.prepare_attn, op

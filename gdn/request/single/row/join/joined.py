# SPDX-License-Identifier: Apache-2.0
"""Load an unmodified upstream parent, then the three edited Ascend modules."""
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slot"))
import source_slot as src

NPU = "vllm_ascend/worker/v2/model_runner.py"
SHA = "0cf772339fc737b500f96d729281b43377960ace28d969b58c0d8e0d96856474"


def load(root, parent):
    # The consumer runs with the staged row-aware model runner. The independent
    # JIT process needs only the operator and the table class on pristine sources.
    cls, attend, op = parent
    if not (root / NPU).exists():
        with patch.dict(src.PIN, {NPU: SHA}):
            (root / NPU).parent.mkdir(parents=True, exist_ok=True)
            (root / NPU).write_bytes(src._fetch(NPU))
    for name in (src.TABLE, src.OP):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(src._fetch(name))
    subprocess.run(["git", "apply", "--whitespace=error", HERE / "join.patch"], cwd=root, check=True)
    imports = {
        "vllm.v1.worker.gpu.block_table": NS(BlockTables=cls.__bases__[0], _load_ptr=op._load_ptr),
        "vllm.triton_utils": NS(tl=src.tl, triton=src.triton),
        "vllm.v1.attention.backends.utils": NS(PAD_SLOT_ID=-1),
    }
    with patch.dict(sys.modules, imports), patch.dict(os.environ, VLLM_ASCEND_JOIN_TABLE_SLOTS="1"):
        ops = src._module(src.OP[:-3].replace("/", "."), root / src.OP)
        table = src._module(src.TABLE[:-3].replace("/", "."), root / src.TABLE)
    assert table._JOIN_TABLE_SLOTS and table._gather_single_with_slots is ops._gather_single_with_slots
    return table.AscendBlockTables, ops


def workers(root, req, cls):
    parent = src.load(root, False)
    table, op = load(root, parent)
    base = type("GPUModelRunner", (cls,), {"prepare_attn": parent[1]})
    # Keep the actual class and super() so the prefill falls through to vLLM.
    body = src._select(ast.parse((root / NPU).read_bytes()).body, "NPUModelRunner")
    body.body = [src._select(body.body, "prepare_attn")]
    scope = dict(GPUModelRunner=base)
    req.extract(root / NPU, [body], scope)
    child = scope["NPUModelRunner"]
    return ((base, parent), (child, (table, child.prepare_attn, op)))

# SPDX-License-Identifier: Apache-2.0
"""Apply the dense alternative to a fresh Ascend tree and execute its real import gate."""
import ast
import inspect
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import source


def producers(root):
    original, _ = source._prepare(root)
    candidate = root / "dense"
    shutil.copytree(original, candidate)
    subprocess.run(["git", "apply", HERE / "dense.patch"], cwd=candidate, check=True)
    base = source._producer(original, None)
    test = source._producer(candidate, None)
    mod = source._load("_dense_only", candidate / Path(source.PREPARE).with_name("gdn_prepare_dense.py"),
                       source._Torch(), {})
    scope = inspect.getclosurevars(inspect.unwrap(test)).nonlocals["scope"]
    path = candidate / source.GDN
    node, = [n for n in ast.parse(path.read_bytes()).body
             if isinstance(n, ast.If) and "VLLM_ASCEND_GDN_DENSE_PREFILL" in ast.unparse(n.test)]
    for flag in ("0", "1"):
        scope["os"] = NS(environ={"VLLM_ASCEND_GDN_DENSE_PREFILL": flag})
        with patch.dict(sys.modules, {"vllm_ascend.ops.triton.fla": NS(gdn_prepare_dense=mod)}):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        assert scope["_gdn_dense"] is (mod if flag == "1" else None)
    test.kernel = mod._pack_live
    test.context = scope["get_forward_context"]()
    return base, test

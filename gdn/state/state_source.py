"""Load just the pinned state kernels. No vLLM install or NPU driver required."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE.parent / "sources.json").read_text())["vllm"]
FILE = "vllm_ascend/ops/triton/mamba/state_index.py"
DIGEST = "03debd381d4101279fff9f9cf8216ccc2b92666e2246427519a0f57fea8d7d66"


def modules(root):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    url = f"https://raw.githubusercontent.com/{SPEC['repo']}/{SPEC['rev']}/{FILE}"
    path = root / "original" / FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "45", url, "-o", path], check=True)
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != DIGEST:
        raise ValueError("unexpected state_index.py")
    candidate = root / "candidate" / FILE
    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_bytes(original)
    subprocess.run(["git", "apply", HERE / "state-index.patch"], cwd=root / "candidate", check=True)
    result = {}
    with patch.dict(sys.modules, {"vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton)}):
        for name, src in (("original", path), ("candidate", candidate)):
            spec = importlib.util.spec_from_file_location("state_" + name, src)
            result[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(result[name])
    return result

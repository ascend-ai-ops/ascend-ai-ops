# SPDX-License-Identifier: Apache-2.0
"""Load pinned GDN sources, applying the aligned producer after the standalone builder."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import source_graph as base

PIN = json.loads((HERE / "pin.json").read_text())
HYBRID = "vllm_ascend/worker/v2/model_states/mamba_hybrid.py"


def stage(root, full=True):
    _, align = base.stage(root, full=full)
    with patch.dict(base.src.PIN, PIN["original"]):
        path = root / HYBRID
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base.src._fetch(HYBRID))
    for stage_name in ("original", "modified"):
        if stage_name == "modified":
            subprocess.run(["git", "apply", "--whitespace=error", HERE / "aligned.patch"], cwd=root, check=True)
        for name in PIN["modified"]:
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == PIN[stage_name][name]
    with patch.dict(sys.modules, {"vllm.triton_utils": NS(tl=base.src.tl, triton=base.src.triton)}):
        return base.src._module("_joined_gdn_graph", root / base.OP), align

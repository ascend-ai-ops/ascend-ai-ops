# SPDX-License-Identifier: Apache-2.0
"""Stage the three-group delta on the already verified aligned producer."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import joined_source as joined
from joined_source import base, HYBRID


def stage(root, full=True):
    _, align = joined.stage(root, full=full)
    subprocess.run(["git", "apply", "--whitespace=error", HERE / "three.patch"], cwd=root, check=True)
    with patch.dict(sys.modules, {"vllm.triton_utils": NS(tl=base.src.tl, triton=base.src.triton)}):
        return base.src._module("_three_gdn_graph", root / base.OP), align

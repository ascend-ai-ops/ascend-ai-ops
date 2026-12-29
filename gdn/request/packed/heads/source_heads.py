# SPDX-License-Identifier: Apache-2.0
"""Load the independent grouped-head patch through the existing recurrent harness."""

import hashlib
import importlib.util
from pathlib import Path
import subprocess
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RECURRENT = HERE.parents[1] / "recurrent"
CANDIDATE = "49f95e3bb96ae1c20ac23564d61b3ef97936e642810e9d831080446a6231a7a6"


def _load_consumer():
    spec = importlib.util.spec_from_file_location("_heads_consumer", RECURRENT / "consumer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


consumer = _load_consumer()


def module(root: Path):
    """Apply only grouped.patch. Keep the caller's unmodified source and loader intact."""
    original = root / "recurrent_original" / consumer.FILE
    data = original.read_bytes() if original.exists() else consumer._upstream()
    if hashlib.sha256(data).hexdigest() != consumer.ORIGINAL:
        raise ValueError("unexpected upstream recurrent kernel")
    work = root / "recurrent_grouped"
    path = work / consumer.FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    subprocess.run(["git", "apply", HERE / "grouped.patch"], cwd=work, check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CANDIDATE:
        raise ValueError("unexpected grouped recurrent kernel")
    # Reuse only the existing import aliases and interpreter math bindings.
    with patch.object(consumer, "source", return_value=path):
        return consumer.module(root, True)

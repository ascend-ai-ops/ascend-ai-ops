"""Feed one shared V2 allocation to the convolution and recurrent consumers."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
from collections.abc import Sequence
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import validate as tile

ring, sha = tile.ring, tile.sha
flow = ring.flow
torch = flow.torch
REV = "5275f4bf77327d27259ec55a613039cce1b95772"
ATTN = "vllm_ascend/worker/v2/attn_utils.py"
PIN = "9c1f25fad39ba64dc8583c95875796760b9f84ace8bce6b0703ff3b2bba4ce2c"
HEADER = "8702f28899f21f658bc142494cb48f7255cd7914eedfd4461048049e741915ee"
UPDATE = "287b0c761efc66f31521cb5d36454686919a707705c79067a6069d4624a9ad57"
PITCH = 3 * 8192 * 2 + 32 * 128 * 128 * 4 + 64


def view_factory():
    data = subprocess.check_output(["curl", "-fsS", "--max-time", "45", "--retry", "3",
        f"https://raw.githubusercontent.com/vllm-project/vllm-ascend/{REV}/{ATTN}"])
    assert hashlib.sha256(data).hexdigest() == PIN
    node, = [n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef)
             and n.name == "create_cache_component_views"]
    scope = dict(Sequence=Sequence, torch=torch, math=math, get_dtype_size=lambda dtype: dtype.itemsize)
    exec(compile(ast.Module(body=[node], type_ignores=[]), ATTN, "exec"), scope)
    return scope[node.name]


def shared_pages(shape):
    assert tuple(shape) == (32, 128, 128)
    engine = flow.active
    raw = torch.full((4, PITCH), 37, dtype=torch.uint8)
    conv, state = factory(raw.flatten(), [(4, 3, 8192), (4, *shape)],
                          [torch.bfloat16, torch.float32], PITCH)
    assert conv.stride() == (PITCH // 2, 8192, 1) and conv.data_ptr() % 32 == 0
    assert state.stride(0) == PITCH // 4 and state.data_ptr() == conv.data_ptr() + 49152
    conv.zero_()
    _, initial = old_pages(shape)
    state.copy_(initial)
    engine.shared = raw, conv
    engine.history = conv[3:]
    return raw, state


def stage(root):
    original, merged = tile.stage(root)
    top = merged.parents[len(Path(tile.upstream.HEADER).parts) - 1]
    subprocess.run(["git", "apply", HERE / "hybrid.patch"], cwd=top, check=True)
    assert sha(merged) == HEADER and sha(merged.with_name("causal_conv1d_update.h")) == UPDATE
    return original, merged


def build(header, tmp, candidate):
    work = tmp / "shared"
    work.mkdir()
    base = ring.HERE
    for name in ("source.py", "bridge.py", "ring.cc"):
        shutil.copyfile(base / name, work / name)
    for delta in (base / "rows/model.patch", HERE.parent / "check.patch", HERE / "slot-model.patch"):
        subprocess.run(["git", "apply", "--whitespace=error", delta], cwd=work, check=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    model = flow.load("slot_" + str(candidate), work / "bridge.py")
    if candidate:
        model.sources.CANDIDATE = HEADER
        model.sources.PIN[model.sources.KERNEL + "causal_conv1d_update.h"] = UPDATE
    else:
        model.sources.CANDIDATE = model.sources.ORIGINAL
    return model.build(header, work, candidate, lambda: flow.active.shared)


def main(folder, root):
    global old_pages, factory
    pages = ring.single.req.pages
    old_pages, factory = pages.pages, view_factory()
    src = SimpleNamespace(prepare=stage, REV=tile.upstream.REV, CANDIDATE=HEADER, PIN=tile.upstream.PIN)
    with patch.object(ring, "src", src), patch.object(ring, "bridge", SimpleNamespace(build=build)), \
            patch.object(pages, "pages", shared_pages):
        ring.main(folder, root)
    path = folder / "ring.json"
    result = json.loads(path.read_text())
    assert result["ascend"] == REV
    prior = HERE.parent / "evidence" / result["arch"] / "compact.json"
    compact = json.loads(prior.read_text())
    for label, entry in result["variants"].items():
        counts = entry["per_decode"]
        assert counts["slot_bytes"] == PITCH and counts["history_pitch"] == PITCH // 2
        assert counts["protected_bytes"] == 4 * PITCH - 49152
        assert all(counts[k] == v for k, v in compact["variants"][label]["per_decode"].items())
    result.update(view_source={ATTN: PIN}, synthetic_padding=64, compact_manifest=sha(prior),
                  candidate_update=UPDATE, patches={**compact["patches"], "hybrid.patch": sha(HERE / "hybrid.patch")},
                  slot_model=sha(HERE / "slot-model.patch"))
    (folder / "shared.json").write_text(json.dumps(result, indent=2) + "\n")
    path.unlink()


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[2]), Path(tmp))

"""Validate compact UPDATE buffer reservations inside the staged V2 request."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import compare as rows
import bridge_tile

ring, upstream, sha = rows.ring, rows.upstream, rows.sha


def stage(root):
    original, merged = rows.stage(root)
    top = merged.parents[len(Path(upstream.HEADER).parts) - 1]
    subprocess.run(["git", "apply", HERE / "tile.patch"], cwd=top, check=True)
    assert sha(merged) == bridge_tile.CANDIDATE
    assert sha(merged.with_name("causal_conv1d_update.h")) == bridge_tile.UPDATE
    return original, merged


def main(folder, root):
    staged = SimpleNamespace(prepare=stage, REV=upstream.REV, CANDIDATE=bridge_tile.CANDIDATE,
                             PIN=upstream.PIN)
    with patch.object(ring, "src", staged), patch.object(ring, "bridge", bridge_tile):
        ring.main(folder, root)
    path = folder / "ring.json"
    result = json.loads(path.read_text())
    old = HERE.parent / "evidence" / result["arch"] / "rows.json"
    prior = json.loads(old.read_text())
    assert result["sources"] == prior["sources"]
    assert prior["candidate_header"] == rows.bridge_rows.CANDIDATE
    assert prior["patches"]["ring.patch"] == result.pop("patch")
    assert prior["patches"]["rows.patch"] == sha(HERE.parent / "rows.patch")
    assert prior["model_patch"] == sha(HERE.parent / "model.patch")
    changes = {}
    for label in ("original", "candidate"):
        variant = result["variants"][label]
        previous = prior["variants"][label]
        now, before = variant["per_decode"], previous["per_decode"]
        stride = 512 if label == "candidate" else 4096
        assert now["tile_step"] == stride
        assert now["ub_bytes_per_task"] == (5 * 2 + 2 * 2 + 8 * 4) * stride
        assert all(now[k] == v for k, v in before.items() if k != "tile_step")
        a, b = (z["request"]["recurrence"]["steps"] for z in (variant, previous))
        changes[label] = {k:[u["offset"] for u, v in zip(a, b, strict=True) if u[k] != v[k]] for k in a[0]}
    result.update(previous_manifest=sha(old), changed_from_previous_runner=changes,
                  candidate_update=bridge_tile.UPDATE, model_patch=prior["model_patch"],
                  compact_model_patch=sha(HERE / "check.patch"),
                  patches={**prior["patches"], "tile.patch":sha(HERE / "tile.patch")})
    print("verified both reservations", changes, flush=True)
    (folder / "compact.json").write_text(json.dumps(result, indent=2) + "\n")
    path.unlink()


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[2]), Path(tmp))

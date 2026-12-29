"""Replay the exact original and the combined event + strided-transfer candidate."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay_ring as ring
import bridge_rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(root):
    baseline, merged = upstream.prepare(root)
    top = merged.parents[len(Path(upstream.HEADER).parts) - 1]
    assert top / upstream.HEADER == merged
    subprocess.run(["git", "apply", HERE / "rows.patch"], cwd=top, check=True)
    assert sha(baseline) == upstream.ORIGINAL and sha(merged) == bridge_rows.CANDIDATE
    return baseline, merged


upstream = ring.src


def main(folder, root):
    staged = SimpleNamespace(prepare=stage, REV=upstream.REV, CANDIDATE=bridge_rows.CANDIDATE,
                             PIN=upstream.PIN)
    with patch.object(ring, "src", staged), patch.object(ring, "bridge", bridge_rows):
        ring.main(folder, root)
    path = folder / "ring.json"
    result = json.loads(path.read_text())
    result["patches"] = {"ring.patch":result.pop("patch"), "rows.patch":sha(HERE / "rows.patch")}
    result["model_patch"] = sha(HERE / "model.patch")
    old = HERE.parent / "evidence" / result["arch"] / "ring.json"
    prior = json.loads(old.read_text())
    assert prior["candidate_header"] == upstream.CANDIDATE and result["sources"] == prior["sources"]
    deltas = {}
    for label in ("original", "candidate"):
        variant = result["variants"][label]
        previous = prior["variants"][label]
        now, before = variant["per_decode"], previous["per_decode"]
        assert all(now[k] == v for k, v in before.items())
        assert (now["mte2_calls"], now["mte3_calls"]) == ((128, 64) if label == "original" else (48, 32))
        for kind in ("weight_batches", "history_read_batches", "history_write_batches"):
            assert now[kind] == (0 if label == "original" else 16)
        runs = [z["request"]["recurrence"]["steps"] for z in (variant, previous)]
        deltas[label] = {k:[u["offset"] for u, v in zip(*runs, strict=True) if u[k] != v[k]] for k in runs[0][0]}
    result.update(previous_manifest=sha(old), changed_from_previous_runner=deltas,
                  avoided_copy_calls=15*((128+64)-(48+32)))
    print("pair OK", result["avoided_copy_calls"], deltas, flush=True)
    (folder / "rows.json").write_text(json.dumps(result, indent=2) + "\n")
    path.unlink()


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[2]), Path(tmp))

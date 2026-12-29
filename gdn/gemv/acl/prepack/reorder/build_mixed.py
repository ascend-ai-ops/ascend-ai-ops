"""Use the previously verified handler build with the mixed-layout patch only."""
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probe"))
import build_pair as pair

HEADER = HERE / "ArmBlockedReorder.h"
PATCH = HERE / "blocked.patch"
FLAG = "-DVLLM_ARM_BF16_BLOCKED_REORDER=1"


def mixed_source(root, original):
    base = pair.base
    tree = root / "blocked"
    source = tree / pair.SOURCE
    source.parent.mkdir(parents=True)
    shutil.copyfile(original, source)
    shutil.copyfile(HEADER, source.parent / HEADER.name)
    base.run("git", "init", "-q", tree)
    base.run("git", "-C", tree, "apply", "--check", PATCH)
    base.run("git", "-C", tree, "apply", "--whitespace=error", PATCH)
    raw = original.read_bytes()
    candidate = source.read_bytes()
    suffix = raw[raw.index(b"void DNNLMatMulPrimitiveHandler::set_runtime_memory_ptr"):]
    assert candidate != raw and candidate.endswith(suffix)
    assert b"ArmBlockedReorder.h" in candidate
    return source


def main(root):
    assert __debug__
    pair.PATCH = PATCH
    pair.FLAG = FLAG
    pair.patched_copy = mixed_source
    pair.main(root)
    path = root / "pair.json"
    report = json.loads(path.read_text())
    assert report["candidate_flag"] == FLAG
    report["sha256"][HEADER.name] = pair.base.digest(HEADER)
    report["sha256"][Path(__file__).name] = pair.base.digest(Path(__file__))
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

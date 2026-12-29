"""Read-only file checks for one pinned FLA source stage."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def check(root, label):
    here = Path(__file__).resolve().parent
    doc = json.loads((here / "manifest.json").read_text())
    for name, expected in doc["stages"][label]["files"].items():
        source = (root / name).resolve()
        if not source.is_relative_to(root) or sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected {label} source {name}")
    for name, expected in doc["bundle"].items():
        if sha256((here / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected bundle file {name}")
    print("verified", doc["repo"], doc["revision"], label)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True), sys.argv[2])

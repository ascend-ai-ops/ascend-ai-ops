# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Read-only package and TileLang checkout verification with no network access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

KIT = Path(__file__).resolve().parent


def verify(tl, stage):
    doc = json.loads((KIT / "manifest.json").read_text())
    for root, files in ((KIT, doc["bundle"]), (tl.resolve(strict=True), doc["upstream"][stage])):
        for name, digest in files.items():
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(root) or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"invalid {stage} source or package file {name}")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tl", type=Path)
    parser.add_argument("stage", choices=["original", "patched"])
    args = parser.parse_args()
    doc = verify(args.tl, args.stage)
    print("Verified files for", doc["repo"], doc["revision"], args.stage)

# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Install or undo a complete, hash-checked pair of A2 source changes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

KIT = Path(__file__).resolve().parent
HEADER = "src/target/gdn_vector_units.h"
BINDING = "vllm_ascend/ops/tilelang/gdn_a2_norm.py"


def check_files(root, files):
    for name, digest in files.items():
        path = root / name
        if not path.is_relative_to(root) or path.resolve() != path or path.is_symlink():
            raise ValueError(f"unexpected path for {name}")
        if digest is None:
            if path.exists():
                raise ValueError(f"refusing to overwrite {name}")
        elif not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source mismatch for {name}")


def verify(root, stage, consumer=False):
    root = root.resolve(strict=True)
    doc = json.loads((KIT / "manifest.json").read_bytes())
    check_files(KIT, doc["bundle"])
    record = doc["consumer"] if consumer else doc
    if (root / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        if head != record["revision"]:
            raise ValueError(f"expected {record['repo']} at {record['revision']}")
    check_files(root, record["upstream"][stage])
    return doc


def addition(name, data):
    if not data.endswith(b"\n"):
        raise ValueError(f"incomplete file: {name}")
    lines = data.splitlines(keepends=True)
    header = (f"diff --git a/{name} b/{name}\nnew file mode 100644\n"
              f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1,{len(lines)} @@\n")
    return header.encode() + b"".join(b"+" + line for line in lines)


def apply(root, action, consumer):
    reverse = action == "rollback"
    before, after = ("vector", "original") if reverse else ("original", "vector")
    verify(root, before, consumer)
    if consumer:
        delta = (KIT / "consumer/consumer.patch").read_bytes()
        delta += addition(BINDING, (KIT / "consumer/binding.py").read_bytes())
    else:
        delta = (KIT / "patches/tilelang.patch").read_bytes()
        delta += addition(HEADER, (KIT / "generated/gdn_vector_units.h").read_bytes())
    args = ["git", "apply", "--whitespace=nowarn"]
    if reverse:
        args.append("--reverse")
    for extra in (["--check"], []):
        subprocess.run([*args, *extra, "-"], input=delta, cwd=root, check=True)
    verify(root, after, consumer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("original", "install", "vector", "rollback"))
    parser.add_argument("--consumer", action="store_true", help="target the optional vLLM-Ascend checkout")
    args = parser.parse_args()
    if args.action in ("install", "rollback"):
        apply(args.root, args.action, args.consumer)
    else:
        verify(args.root, args.action, args.consumer)
    print("Verified", args.action, flush=True)

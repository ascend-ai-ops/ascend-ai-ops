# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Offline, checked transitions between clean, reserve-only and vector source trees."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

KIT = Path(__file__).resolve().parent
HEADER = "src/target/gdn_vector_units.h"
TRANSITIONS = {
    "prepare": ("original", "reserve"),
    "install": ("reserve", "vector"),
    "rollback": ("vector", "reserve"),
    "restore": ("reserve", "original"),
}


def verify(tl, stage):
    root = tl.resolve(strict=True)
    doc = json.loads((KIT / "manifest.json").read_text())
    if (root / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        if head != doc["revision"]:
            raise ValueError("unexpected TileLang-Ascend revision")
    for base, files in ((KIT, doc["bundle"]), (root, doc["upstream"][stage])):
        for name, digest in files.items():
            path = base / name
            if path.resolve() != path or not path.is_relative_to(base):
                raise ValueError(f"expected an ordinary path for {name}")
            if digest is None:
                if path.exists() or path.is_symlink():
                    raise ValueError(f"unexpected generated header {name}")
            elif not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"unexpected {stage} source or package file {name}")
    return doc


def header_delta():
    # Make installation and removal of the generated header part of the
    # same git apply operation as all three affected backend sources.
    data = (KIT / "generated/gdn_vector_units.h").read_bytes()
    if not data.endswith(b"\n"):
        raise ValueError("incomplete generated header")
    lines = data.splitlines(keepends=True)
    prelude = (f"diff --git a/{HEADER} b/{HEADER}\nnew file mode 100644\n"
               f"--- /dev/null\n+++ b/{HEADER}\n@@ -0,0 +1,{len(lines)} @@\n")
    return prelude.encode() + b"".join(b"+" + line for line in lines)


def transition(tl, action):
    before, after = TRANSITIONS[action]
    verify(tl, before)
    args = ["git", "apply"]
    if action in ("rollback", "restore"):
        args.append("--reverse")
    if "vector" in (before, after):
        # Keep the exact mixed sources and license comments in the header.
        args.extend(["--unidiff-zero", "--whitespace=nowarn"])
        delta = (KIT / "patches/vector.patch").read_bytes() + header_delta()
    else:
        args.append("--whitespace=error")
        delta = b"".join((KIT / "patches" / f"{n}.patch").read_bytes() for n in ("common", "codegen"))
    for flags in (["--check"], []):
        subprocess.run([*args, *flags, "-"], input=delta, cwd=tl, check=True)
    verify(tl, after)
    print(before, "->", after, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tl", type=Path)
    parser.add_argument("action", choices=[*TRANSITIONS, "original", "reserve", "vector"])
    args = parser.parse_args()
    if args.action in TRANSITIONS:
        transition(args.tl, args.action)
    else:
        verify(args.tl, args.action)
        print("Verified", args.action)

# SPDX-License-Identifier: Apache-2.0
"""Only read files in the source kit and the target plugin. Never import the plugin."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(root, name, expected):
    file = root / name
    if file.is_symlink() or root not in file.resolve().parents:
        raise ValueError(f"unexpected path: {name}")
    if expected is None:
        if file.exists():
            raise ValueError(f"expected absent file: {name}")
    elif not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"source mismatch: {name}")


def verify(plugin, state):
    manifest = json.loads((HERE / "manifest.json").read_text())
    for name, digest in manifest["kit"].items():
        check(HERE, name, digest)
    for name, hashes in manifest["sources"].items():
        check(plugin.resolve(), name, hashes[state])
    print(manifest["revision"], state, len(manifest["sources"]), "source files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plugin", type=Path)
    parser.add_argument("state", choices=("original", "patched"))
    args = parser.parse_args()
    verify(args.plugin, args.state)

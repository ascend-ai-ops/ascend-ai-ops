"""Check, apply or reverse one cumulative stable ABI patch in a pinned FLA tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ENV = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
ENV.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files(root, files):
    for name, expected in files.items():
        path = root / name
        if path.resolve(strict=True) != path or digest(path) != expected:
            raise ValueError(f"unexpected file {path}")


def apply_patch(root, patch, reverse=False):
    cmd = ["git", "apply", "--whitespace=error"]
    if reverse:
        cmd.append("--reverse")
    env = dict(ENV, GIT_CEILING_DIRECTORIES=str(root.parent))
    subprocess.run([*cmd, "--check", patch], cwd=root, env=env, check=True)
    subprocess.run([*cmd, patch], cwd=root, env=env, check=True)


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    stages = manifest["stages"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("verify")
    actions.add_parser("rollback")
    actions.add_parser("apply").add_argument("stage", choices=("reuse", "owner", "workspace"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    check_files(HERE, manifest["bundle"])
    if (root / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, env=ENV, text=True)
        if head.strip() != manifest["revision"]:
            raise ValueError("unexpected FLA checkout revision")
    check_files(root, manifest["unchanged"])
    current = {name: digest(root / name) for name in stages["original"]["files"]}
    before = next((stage for stage, data in stages.items() if data["files"] == current), None)
    if before is None:
        raise ValueError("unrecognized FLA files, refusing to modify this tree")
    check_files(root, current)
    after = before
    if args.action == "apply":
        if before != "original":
            raise ValueError("roll back the current stage before applying another")
        after = args.stage
        apply_patch(root, HERE / stages[after]["patch"])
    elif args.action == "rollback" and before != "original":
        after = "original"
        apply_patch(root, HERE / stages[before]["patch"], reverse=True)
    check_files(root, stages[after]["files"])
    print(json.dumps(dict(action=args.action, before=before, after=after)))


if __name__ == "__main__":
    main()

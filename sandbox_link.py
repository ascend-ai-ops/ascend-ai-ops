"""Verify RSI-Harness's Docker recipe against the RSI-Infra Git LFS pointer."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from portfolio import OWNER

PACKAGE = "RSI_Sandbox_Platform_v0.4.1_Compat_Upgrade.zip"
RECIPE = "platform/scripts/node_docker.sh"
# Frozen historical evidence. Moving either ref needs new paired evidence.
PINS = {"RSI-Harness": "c62a2eeb615eef61f4b55f13426370a3aa384afe",
        "RSI-Infra": "ab4a9e704b10941ab58b7289c2bb5202ae07ff6a"}
DIGEST = "cabe9826175d37e51df2ca12cfcbd9e5c52180454087fad725e35e84f63e9f46"
JOB = "https://github.com/lsjfy-open-com/RSI-Harness/actions/runs/46339671946/job/141588097732"


def evidence(repos):
    if any(repos[name]["commit"] != sha for name, sha in PINS.items()):
        raise ValueError("sandbox evidence belongs to a different repository pair")
    return dict(package=PACKAGE, sha256=DIGEST, bytes=479022, historical_docker_job=JOB,
                consumer="RSI-Harness", supplier="RSI-Infra", scope="docker-fixture-only")


def compare(link, script, pointer):
    fields = re.findall(r"^PLATFORM_(ZIP|URL|SHA256)=(.*)$", script, re.M)
    url = '"https://media.githubusercontent.com/media/lsjfy-open-com/RSI-Infra/main/$PLATFORM_ZIP"'
    expected = [("ZIP", link["package"]), ("URL", url), ("SHA256", link["sha256"])]
    if fields != expected:
        raise ValueError("Docker recipe source or digest mismatch")
    if pointer.splitlines() != ["version https://git-lfs.github.com/spec/v1",
                                "oid sha256:" + link["sha256"], "size " + str(link["bytes"])]:
        raise ValueError("LFS pointer mismatch")


def blob(path, name, filename):
    if (path / "PAUSE").exists():
        raise ValueError("paused: " + name)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], timeout=10,
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
                     GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")).decode("utf-8")

    if git("remote", "get-url", "origin").strip().removesuffix(".git") != f"https://github.com/{OWNER}/{name}":
        raise ValueError("wrong source: " + name)
    if git("ls-tree", "--name-only", PINS[name], "--", "PAUSE"):
        raise ValueError("paused tree: " + name)
    # cat-file reads the committed blob. No LFS smudge, download or script execution.
    return git("cat-file", "blob", PINS[name] + ":" + filename)


if __name__ == "__main__":
    from control import plan, read
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harness", type=Path)
    parser.add_argument("infra", type=Path)
    args = parser.parse_args()
    lock = read()
    plan(lock)
    link = evidence(lock["repositories"])
    compare(link, blob(args.harness, "RSI-Harness", RECIPE), blob(args.infra, "RSI-Infra", PACKAGE))
    print(json.dumps(dict(link, local="recipe and pointer agree"), indent=2))

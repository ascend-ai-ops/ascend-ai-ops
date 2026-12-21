"""Offline source checks for one locked pair. No imports or execution of target code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

FORK = "vllm-ascend"
AB = "vllm-ascend-dispatch-ab"
PINS = {FORK: "6fd6ea161b904ee4b379f6a18bc29d3e076cf25a", AB: "bc2f051b79034da94a8a7554731bc61d982ecd8b"}
SOURCES = {
    "vllm_ascend/compilation/updatable_graph.py": "missing",
    "vllm_ascend/compilation/acl_graph.py": "changed",
    "vllm_ascend/attention/attention_v1.py": "changed",
    "vllm_ascend/attention/utils.py": "changed",
    "vllm_ascend/attention/attention_mask.py": "identical",
}
EXPECTED = {
    "schema": "vllm-ascend.source-pair.v1", "commits": PINS,
    "scope": "source_only_no_hardware_or_performance",
    "dispatch_upstream": "28e99314da8b8854e6a915878910953abf8cc8dc",
    "dispatch_sources": SOURCES, "dispatch_evidence": "blocked_rebuild_fixture",
    "default_910b_build": {"cann": "9.1.0", "vllm": "v0.27.1", "torch": "2.10.0",
                           "torch-npu": "2.10.0.post4", "triton-ascend": "3.2.2"},
    "add_rms_norm_bias_keys": [10, 11, 12, 13, 14, 20, 21, 22, 23, 30, 31, 32, 33, 34],
}


def _require(ok):
    if not ok:
        raise ValueError("engine source pair mismatch; do not reuse dispatch evidence")


def validate(record, repos):
    """A valid record documents a block. It never authorizes deployment."""
    _require(isinstance(repos, dict))
    for name, sha in PINS.items():
        _require(isinstance(repos.get(name), dict) and repos[name].get("commit") == sha)
    _require(record == EXPECTED and all(type(k) is int for k in record["add_rms_norm_bias_keys"]))
    return record


def _git(repo, *args):
    env = {"PATH": os.environ.get("PATH", os.defpath), "GIT_NO_LAZY_FETCH": "1",
           "GIT_ALLOW_PROTOCOL": "", "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0",
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    return subprocess.check_output(["git", "--no-replace-objects", "-C", repo, *args], env=env, stderr=subprocess.PIPE)


def _dispatch(fork, fixture):
    root = "dispatch_ab_mock/source/"
    manifest = json.loads(_git(fixture, "cat-file", "blob", PINS[AB] + ":" + root + "SOURCES.json"))
    _require(len(manifest["files"]) == len(SOURCES))
    rows = _git(fork, "ls-tree", "-r", PINS[FORK], "--", *SOURCES).decode().splitlines()
    blobs = {row.split("\t")[1]: row.split()[2] for row in rows}
    states = {}
    for item in manifest["files"]:
        path = item["upstream"]
        _require(path in SOURCES and path not in states)
        data = _git(fixture, "cat-file", "blob", PINS[AB] + ":" + root + item["local"])
        _require(hashlib.sha256(data).hexdigest() == item["sha256"])
        blob = _git(fixture, "rev-parse", PINS[AB] + ":" + root + item["local"]).decode().strip()
        _require(blob == item["git_blob_sha"])
        states[path] = "missing" if path not in blobs else "identical" if blobs[path] == blob else "changed"
    return manifest["head_commit"], states


def _routes(host, kernel):
    # Check declared key coverage. FP32 cannot take MULTI_N in this pinned host.
    _require("dtype_key * 10 + mode_key" in host and "dataType == ge::DT_FLOAT16 || isPerformance == 1" in host)
    _require("xDtypeKey == DTYPE_KEY_FP16 || xDtypeKey == DTYPE_KEY_BF16" in host)
    constants = dict(re.findall(r"constexpr uint32_t (DTYPE_KEY_\w+|MODE_\w+) = (\d+);", host))
    keys = {10 * int(d) + int(m) for t, d in constants.items() if t.startswith("DTYPE_KEY_")
            for mode, m in constants.items() if mode.startswith("MODE_")
            and (t, mode) != ("DTYPE_KEY_FP32", "MODE_MULTI_N")}
    branches = sorted(map(int, re.findall(r"TILING_KEY_IS\((\d+)\)", kernel)))
    _require(sorted(keys) == branches)
    return branches


def inspect_pair(fork, fixture, repos):
    for name, worktree in ((FORK, fork), (AB, fixture)):
        _require(repos[name]["commit"] == PINS[name] and not (Path(worktree) / "PAUSE").exists())
        _require(not _git(worktree, "ls-tree", "--name-only", PINS[name], "--", "PAUSE"))

    def read(path):
        return _git(fork, "cat-file", "blob", PINS[FORK] + ":" + path).decode()

    upstream, states = _dispatch(fork, fixture)
    docker = read("Dockerfile")
    _require("-910b-" in docker)
    stack = dict(re.findall(r"^(torch|torch-npu|triton-ascend)==(\S+)$", read("requirements.txt"), re.M))
    stack["vllm"] = re.search(r"^ARG VLLM_TAG=(\S+)$", docker, re.M)[1]
    stack["cann"] = re.search(r'^ARG CANN_VERSION="([^"]+)"$', docker, re.M)[1]
    graph = read("vllm_ascend/compilation/acl_graph.py")
    _require(f'vllm_version_is("{stack["vllm"][1:]}")' in graph and "with set_current_vllm_config(" in graph)
    _require("torch.ops._C_ascend.npu_add_rms_norm_bias(" in read("vllm_ascend/ops/layernorm.py"))
    op = "csrc/moe/add_rms_norm_bias/"
    keys = _routes(read(op + "op_host/add_rms_norm_bias_tiling.cpp"), read(op + "op_kernel/add_rms_norm_bias.cpp"))
    return validate({**EXPECTED, "commits": dict(PINS), "dispatch_upstream": upstream, "dispatch_sources": states,
                     "default_910b_build": stack, "add_rms_norm_bias_keys": keys}, repos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("platform.lock.json"))
    parser.add_argument("--fork", required=True)
    parser.add_argument("--dispatch", required=True)
    args = parser.parse_args()
    repos = json.loads(args.lock.read_text(encoding="utf-8"))["repositories"]
    print(json.dumps(inspect_pair(args.fork, args.dispatch, repos), indent=2, sort_keys=True))

"""Read-only companion registry. A review trigger is never a runtime dependency."""
import re

OWNER = "ascend-ai-ops"
CORE = ("ray-ascend", "inference-rsi")
# Stable GitHub identity, evidence boundary, and entry points into ascend_target.
# Review scope is maintained here, never taken from a remote branch or a report.
COMPANIONS = {
    "ascend-serving": (1507319582, "kind-cpu", ("serving",)),
    "RSI-Harness": (1475474260, "scripted-smoke", ("harness", "sandbox")),
    "RSI-Infra": (1421771893, "sandbox-package", ("sandbox",)),
    "vllm-ascend": (1346331585, "engine-fork", ("vllm-ascend",)),
    "vllm-ascend-dispatch-ab": (1479029691, "host-mock", ("vllm-ascend",)),
}
FORK_PARENT = "vllm-project/vllm-ascend"


def entrypoints(name):
    return (name,) if name in CORE else COMPANIONS[name][2]


def validate_registry(lock):
    repos = lock["repositories"]
    if set(repos) != set(CORE).union(COMPANIONS):
        raise ValueError("repository set")
    for name, (identity, mode, _) in COMPANIONS.items():
        row = repos[name]
        sha = row.get("commit")
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{40}", sha) or sha == "0" * 40:
            raise ValueError("invalid companion pin: " + name)
        expected = dict(branch="main", state=mode, github_id=identity, commit=sha)
        if name == "vllm-ascend":
            expected["upstream"] = FORK_PARENT
        if (row != expected or type(row["github_id"]) is not int
                or not set(entrypoints(name)) <= lock["ascend_target"].keys()):
            raise ValueError("companion identity or scope: " + name)


def inventory(lock):
    validate_registry(lock)
    result = {}
    for name, row in lock["repositories"].items():
        item = {k: row[k] for k in ("branch", "state", "commit")}
        item["review_roots"] = list(entrypoints(name))
        if row["commit"] is not None:
            item["source"] = f"https://github.com/{OWNER}/{name}/tree/{row['commit']}"
        else:
            item["historical_ref"] = row["historical_ref"]
        result[name] = item
    return result

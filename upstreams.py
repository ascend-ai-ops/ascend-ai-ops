"""Public watch pins and impact plans. No checkout, patch application or execution."""
from graphlib import TopologicalSorter
import json
from pathlib import Path
import re

LOCK = Path(__file__).with_name("upstreams.lock.json")
OPERATIONS = "operations"
TUNING = "optimization"
VLLM, NPU, SGL = "vllm-project/vllm", "vllm-project/vllm-ascend", "sgl-project/sglang"
PROM, GRAF = "prometheus/prometheus", "grafana/grafana"
OPS_FORKS = {
    PROM: dict(repository="ascend-ai-ops/prometheus", id=1506911738),
    GRAF: dict(repository="ascend-ai-ops/grafana", id=1506911911),
}
# This is the set of repositories to inspect for each family, not confirmed support.
FAMILIES = {
    "ascend": {VLLM, NPU, SGL, "sgl-project/sgl-kernel-npu", "Ascend/pytorch",
               "Ascend/triton-ascend", "triton-lang/triton", "pytorch/pytorch",
               "kvcache-ai/Mooncake", "Ascend/MindSpeed-RL"},
    "cuda": {VLLM, SGL, "NVIDIA/cutlass", "Dao-AILab/flash-attention",
             "triton-lang/triton", "pytorch/pytorch", "kvcache-ai/Mooncake"},
    "rocm": {VLLM, SGL, "ROCm/aiter", "triton-lang/triton", "pytorch/pytorch",
             "kvcache-ai/Mooncake"},
    "cpu": {"ggml-org/llama.cpp", "uxlfoundation/oneDNN", "pytorch/pytorch"},
}
RL = {"verl-project/verl", "microsoft/agent-lightning", "Ascend/MindSpeed-RL"}
TASKS = {
    "prefill": ["input-length-buckets", "chunk-budget", "attention-reference", "ttft-p95"],
    "decode": ["concurrency", "continuous-batch", "kv-layout", "inter-token-p95"],
    "moe": ["expert-skew", "routing-parity", "all-to-all-bytes", "link-saturation"],
    "rl": ["policy-version", "rollout-freshness", "holdout-separation", "training-progress"],
}
# Pin inventory membership independently of branch movement.
TRUSTED = {
    "Ascend/MindSpeed-RL": (951963613, "master", "optimization"),
    "Ascend/mind-cluster": (1142432397, "master", "operations"),
    "Ascend/pytorch": (401548015, "master", "optimization"),
    "Ascend/ray-ascend": (1144751552, "master", "operations"),
    "Ascend/triton-ascend": (992391352, "main", "optimization"),
    "Dao-AILab/flash-attention": (494232964, "main", "optimization"),
    "NVIDIA/cutlass": (112542515, "main", "optimization"),
    "NVIDIA/dcgm-exporter": (395039200, "main", "operations"),
    "ROCm/aiter": (886637961, "main", "optimization"),
    "ROCm/device-metrics-exporter": (888704537, "main", "operations"),
    "containerd/containerd": (46089560, "main", "operations"),
    "firecracker-microvm/firecracker": (107505869, "main", "operations"),
    "ggml-org/llama.cpp": (612354784, "master", "optimization"),
    "google/cadvisor": (20653934, "master", "operations"),
    "grafana/grafana": (15111821, "main", "operations"),
    "grafana/loki": (129717717, "main", "operations"),
    "kuberay-project/kuberay": (308444913, "master", "operations"),
    "kubernetes/kubernetes": (20580498, "master", "operations"),
    "kubevirt/kubevirt": (76686583, "main", "operations"),
    "kvcache-ai/Mooncake": (819733173, "main", "optimization"),
    "microsoft/agent-lightning": (1004147641, "main", "optimization"),
    "open-telemetry/opentelemetry-collector-contrib": (196414933, "main", "operations"),
    "prometheus/alertmanager": (11452538, "main", "operations"),
    "prometheus/node_exporter": (9524057, "master", "operations"),
    "prometheus/prometheus": (6838921, "main", "operations"),
    "pytorch/pytorch": (65600975, "main", "optimization"),
    "ray-project/ray": (71932349, "master", "operations"),
    "sgl-project/sgl-kernel-npu": (1024149182, "main", "optimization"),
    "sgl-project/sglang": (740303686, "main", "optimization"),
    "triton-lang/triton": (23496542, "main", "optimization"),
    "uxlfoundation/oneDNN": (58414589, "main", "optimization"),
    "verl-project/verl": (881221486, "main", "optimization"),
    "vllm-project/vllm": (599547518, "main", "optimization"),
    "vllm-project/vllm-ascend": (924058625, "main", "optimization"),
}


def is_sha(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{40}", s) and s != "0"*40


def catalog(document=None):
    data = json.loads(LOCK.read_text(encoding="utf-8")) if document is None else document
    rows = data["repositories"]
    if data["schema"] != "ops-public/v1" or set(rows) != set(TRUSTED):
        raise ValueError("unrecognized public inventory")
    for name, pin in rows.items():
        if (set(pin) - {"id", "branch", "commit", "role", "track", "review", "paths"}
                or type(pin["id"]) is not int
                or (pin["id"], pin["branch"], pin["track"]) != TRUSTED[name]
                or not is_sha(pin["commit"]) or not re.fullmatch("[a-z-]+", pin["role"])):
            raise ValueError("invalid public source: " + name)
        edges = pin["review"]
        if not isinstance(edges, list) or len(set(edges)) != len(edges) or not set(edges) <= rows.keys():
            raise ValueError("invalid review edges")
        for path, sha in pin.get("paths", {}).items():
            if not re.fullmatch(r"[a-zA-Z0-9_/]+\.py", path) or path.startswith("/") or not is_sha(sha):
                raise ValueError("invalid tracked object")
    tuple(TopologicalSorter({n: p["review"] for n, p in rows.items()}).static_order())
    return rows


def impact(rows, changed, chip=None, task=None):
    """Edges name review recipients. No claim of a build dependency."""
    if not changed or not set(changed) <= rows.keys():
        raise ValueError("unregistered public repository")
    if (chip is not None and chip not in FAMILIES) or (task is not None and task not in TASKS):
        raise ValueError("unknown device family or task")
    relevant = set(rows)
    if chip:
        relevant = FAMILIES[chip] | {n for n, p in rows.items() if p["track"] == OPERATIONS}
        if chip != "ascend":
            relevant -= {"Ascend/ray-ascend", "Ascend/mind-cluster"}
        if chip != "cuda":
            relevant.discard("NVIDIA/dcgm-exporter")
        if chip != "rocm":
            relevant.discard("ROCm/device-metrics-exporter")
        if task in (None, "rl") and chip != "cpu":
            relevant |= RL - {"Ascend/MindSpeed-RL"}
    if task and task != "rl":
        relevant -= RL
    if not set(changed) <= relevant:
        raise ValueError("no review route for requested device or workload")
    touched = set(changed)
    order = TopologicalSorter()
    for name, p in rows.items():
        order.add(name)
        for dest in p["review"]:
            order.add(dest, name)
    for name in order.static_order():
        if name in touched:
            touched.update(set(rows[name]["review"]) & relevant)
    groups = {k: sorted(n for n in touched if rows[n]["track"] == k) for k in (OPERATIONS, TUNING)}
    team = set()
    if NPU in touched:
        team.update(("vllm-ascend", "vllm-ascend-dispatch-ab"))
    if "Ascend/ray-ascend" in touched:
        team.add("ray-ascend")
    components = set()
    if chip in (None, "ascend"):
        routes = {SGL: "sglang-npu", "Ascend/pytorch": "torch_npu",
                  "Ascend/MindSpeed-RL": "mindspeed-rl", "Ascend/mind-cluster": "mindcluster-exporter"}
        components.update(routes[k] for k in touched if k in routes)
    if touched & {"containerd/containerd", "kubevirt/kubevirt", "firecracker-microvm/firecracker"}:
        components.add("sandbox")
    tests = []
    if groups[OPERATIONS]:
        tests.extend(["series-coverage", "stale-or-absent", "tenant-scope", "recovery", "rollback"])
    if groups[TUNING]:
        tests.extend(["same-model-and-trace", "numeric-parity", "fallback", "link-bandwidth",
                      "memory-peak", "effective-throughput", "cost-per-good-request", "rollback"])
        tests.extend(TASKS[task] if task else ["choose-workload"])
    return dict(components=sorted(components), sources=sorted(set(changed)), review=groups, team_reviews=sorted(team),
                device_family=chip, task=task, checks=list(dict.fromkeys(tests)),
                action="review-only", auto_upgrade=False, release=False)


def probe(name, pin, fetch):
    """One unauthenticated GET by stable ID, then verify canonical owner/name and ref."""
    from http.client import HTTPException
    if name not in TRUSTED or (pin["id"], pin["branch"], pin["track"]) != TRUSTED[name]:
        raise ValueError("unregistered remote")
    branch = pin["branch"]
    try:
        ref = fetch(f"/repositories/{pin['id']}/git/ref/heads/{branch}")
        sha = ref["object"]["sha"]
        if (ref["ref"] != "refs/heads/" + branch or ref["object"]["type"] != "commit"
                or ref["url"] != f"https://api.github.com/repos/{name}/git/refs/heads/{branch}"
                or not is_sha(sha)):
            raise ValueError("mismatched repository or ref")
        return {"status": "pinned" if pin["commit"] == sha else "changed", "head": sha}
    except (OSError, HTTPException, KeyError, TypeError, ValueError, AttributeError):
        return {"status": "unknown"}


def observe(rows, names, fetch):
    from concurrent.futures import ThreadPoolExecutor
    selected = sorted(set(names))
    if not selected or not set(selected) <= rows.keys():
        raise ValueError("select known upstreams")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip(selected, pool.map(lambda n: probe(n, rows[n], fetch), selected)))
    changed = [n for n in selected if results[n]["status"] == "changed"]
    return {"repositories": results, "release": False,
            "unresolved": [n for n in selected if results[n]["status"] == "unknown"],
            "review": impact(rows, changed) if changed else None}


def comparison(rows, record, chip=None):
    """Classify a supplied, already reviewed file list. No source or diff is executed."""
    name = record["repository"]
    base, head, files = record["base"], record["head"], record["files"]
    if (name not in rows or base != rows[name]["commit"] or not is_sha(head) or base == head
            or type(record["ahead"]) is not int or record["ahead"] <= 0
            or not isinstance(files, list) or not files or any(not isinstance(p, str) or not p
                or p.startswith("/") or ".." in p.split("/") for p in files)
            or len(set(files)) != len(files)):
        raise ValueError("unmatched or incomplete upstream comparison")
    groups = {}
    checks = set()
    for path in files:
        parts = path.lower().split("/")
        if parts[0] in ("test", "tests"):
            domain = "test-only"
        elif "nvidia" in parts or "cuda" in parts:
            domain = "cuda"
        elif "amd" in parts or "rocm" in parts:
            domain = "rocm"
        elif "npu" in parts or "ascend" in parts:
            domain = "ascend"
        else:
            domain = "shared-or-unknown"
        groups.setdefault(domain, []).append(path)
        if domain == "test-only" or (chip and domain not in ("shared-or-unknown", chip)):
            continue
        if any(term in parts for term in ("models", "model_executor")):
            checks.update(("model-config", "load-checkpoint", "output-parity"))
        if "moe" in path.lower():
            checks.update(("expert-routing", "expert-load-skew"))
        if any(term in parts for term in ("ops", "kernel", "kernels", "csrc")):
            checks.update(("host-device-dispatch", "precision-tolerance", "shape-boundaries"))
        if "scheduler" in path.lower():
            checks.update(("queue-fairness", "preemption", "kv-budget"))
    return {"groups": groups, "additional_checks": sorted(checks),
            "compare": f"https://github.com/{name}/compare/{base}...{head}",
            "status": "unverified-candidate", "release": False}

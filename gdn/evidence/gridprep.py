"""Verify the retained eager grids and repeat the original paired decision offline."""
import json

from check import ARCHES, BASE, load, sha
from lookup import decision


def routes(records):
    assert [(r["rows"], r["heads"], r["cores"], r["exact"]) for r in records] == [
        (16, 32, 2, True), (17, 32, 2, True), (17, 32, 3, True), (65, 32, 48, True),
        (0, 32, 48, True), (17, 16, 48, True), (17, 32, 3, False),
    ]
    for record in records:
        n, heads, cores = record["rows"], record["heads"], record["cores"]
        short = heads == 32 and 0 < n <= min(64, 8 * cores)
        assert record["grid"] == [(n + 7) // 8 if short else cores, 1]
        assert record["scalars"] == [1, heads, n, 1.0, 20.0]
        assert record["options"] == dict(OUTPUT_RAW_BETA=False, BLK_HEADS=32 if short else 8,
                                         BLK_BATCHES=8 if short else 64, SHORT_32=short,
                                         ROW_ITER=1 if short else (n + 64 * cores - 1) // (64 * cores))
        assert record["cdiv_calls"] == ([1, 0 if record["exact"] else 1] if short else [2, 2])


def review(arch, index):
    data = load(arch, "gridprep")
    previous = load(arch, "allocation")
    entry = index[data["run"]]
    job = entry["jobs"][arch]
    prior = index[previous["run"]]["jobs"][arch]
    assert data["arch"] == arch and data["commit"] == entry["commit"]
    assert job["files"]["gridprep.json"] == sha(BASE / arch / "gridprep.json")
    assert prior["files"]["allocation.json"] == sha(BASE / arch / "allocation.json")
    assert data["patch_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    for field in ("backend", "torch", "tilelang", "target", "live_sha256", "clocks"):
        assert data[field] == previous[field]
    for field in ("launches", "profile", "cache_entries"):
        assert data["prefix"][field] == data["gridprep"][field] == previous["prefix"][field]
    checks = data["prefix"]["checks"]
    assert checks == data["gridprep"]["checks"] and len(checks) == 4
    assert data["result_sha256"] == [x["result_sha256"] for x in checks]
    assert data["independent_outputs"] == 16
    old = previous["prefix"]["checks"]
    assert [x["input_sha256"] for x in old] == [x["input_sha256"] for x in checks]
    changed = [i for i, (a, b) in enumerate(zip(old, checks)) if a["result_sha256"] != b["result_sha256"]]
    print("historical output digest changes", prior["cpu"], "->", job["cpu"], changed)
    if prior["cpu"] == job["cpu"]:
        assert not changed
    # Use an earlier prefix run on the same model to check the four joint
    # digests independently of the last runner assignment.
    source = {"aarch64": "lookup", "x86_64": "timing"}[arch]
    matched = load(arch, source)
    host = index[matched["run"]]["jobs"][arch]
    assert host["files"][source + ".json"] == sha(BASE / arch / (source + ".json"))
    assert host["cpu"] == job["cpu"] and matched["prefix"]["checks"] == checks
    print(arch, "same-model inputs and results match", matched["run"])
    routes(data["routes"])
    for name in ("prefix", "gridprep"):
        diag = data[name]["diagnostic"]
        assert diag["columns"] == ["shape_cores_ns", "select_ns"]
        assert len(diag["samples"]) == 8 and all(len(s) == 2 and min(s) > 0 for s in diag["samples"])
        sites = diag["sites"]
        assert all(s[:2] == ["fused_gdn_gating.py", "fused_gdn_gating_patch"] for s in sites.values())
        assert sites["entry"][2] < sites["select"][2] < sites["end"][2]
        shape, select = (sum(column) / 4000 for column in zip(*diag["samples"]))
        print(arch, name, f"shape+cores={shape:.3f} select={select:.3f} us/request (diagnostic)")
    accepted = decision(arch, job, data, "gridprep")
    gates, totals, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gates)/sum(totals):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain gridprep" if all(decisions.values()) else "keep original grid calculation")

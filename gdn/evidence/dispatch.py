"""Verify eager launch routes and score archived paired windows without Torch."""
import json

from check import ARCHES, BASE, load, sha
from lookup import decision


def review(arch, index):
    data = load(arch, "dispatch")
    prior = load(arch, "gridprep")
    entry = index[data["run"]]
    job = entry["jobs"][arch]
    previous = index[prior["run"]]["jobs"][arch]
    assert data["arch"] == arch and data["commit"] == entry["commit"]
    assert job["files"]["dispatch.json"] == sha(BASE / arch / "dispatch.json")
    assert previous["files"]["gridprep.json"] == sha(BASE / arch / "gridprep.json")
    assert data["patch_sha256"] == sha(BASE.parent / "bridge/vllm-dispatch.patch")
    assert data["grid_sha256"] == prior["patch_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    for field in ("backend", "torch", "tilelang", "target", "live_sha256", "clocks"):
        assert data[field] == prior[field]
    assert data["triton"] in ("3.6.0", "3.6.0.post3")
    assert data["pre_hook_options"][:5] == [
        ["OUTPUT_RAW_BETA", False], ["BLK_HEADS", 32], ["BLK_BATCHES", 8],
        ["ROW_ITER", 1], ["SHORT_32", True],
    ]
    assert [k for k, _ in data["pre_hook_options"][5:]] == ["debug", "instrumentation_mode"]
    assert set(data["routes"]) == {"eager", "general", "capturing", "unknown_capture", "compiling", "custom_getitem"}
    for route, values in data["routes"].items():
        short = route != "general"
        assert values == dict(direct=route == "eager", grid=[3 if short else 48, 1], short=short)

    # Both variants include the previous round's retained grid calculation.
    for field in ("launches", "cache_entries"):
        assert data["prefix"][field] == data["direct"][field] == prior["gridprep"][field]
    checks = data["prefix"]["checks"]
    assert checks == data["direct"]["checks"] and len(checks) == 4
    assert data["result_sha256"] == [x["result_sha256"] for x in checks]
    assert data["independent_outputs"] == 16
    old = prior["gridprep"]["checks"]
    assert [x["input_sha256"] for x in old] == [x["input_sha256"] for x in checks]
    changes = [i for i, (a, b) in enumerate(zip(old, checks)) if a["result_sha256"] != b["result_sha256"]]
    print("historical output digest changes", previous["cpu"], "->", job["cpu"], changes)
    if previous["cpu"] == job["cpu"]:
        assert not changes
    for name, closures in (("prefix", 4), ("direct", 0)):
        assert data[name]["profile"] == dict(prior["gridprep"]["profile"], __getitem__=closures, run=4)
        diag = data[name]["diagnostic"]
        assert diag["sites"]["grid"][:2] == ["fused_gdn_gating.py", "fused_gdn_gating_patch"]
        assert diag["sites"]["run"][:2] == ["jit.py", "JITFunction.run"]
        ns = diag["dispatch_ns"]
        assert len(ns) == 8 and min(ns) > 0
        print(arch, name, f"grid to run={sum(ns)/4000:.3f} us/request (diagnostic)")
    accepted = decision(arch, job, data, "direct")
    gate, total, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gate)/sum(total):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain direct run" if all(decisions.values()) else "keep indexed launch")

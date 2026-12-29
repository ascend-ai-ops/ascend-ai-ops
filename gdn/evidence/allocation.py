"""Verify retained allocation evidence and apply the existing paired CPU rule."""
import json

from check import ARCHES, BASE, load, sha
from lookup import decision


def review(arch, index):
    data = load(arch, "allocation")
    previous = load(arch, "frontend")
    entry = index[data["run"]]
    job = entry["jobs"][arch]
    prior = index[previous["run"]]["jobs"][arch]
    assert data["arch"] == arch and data["commit"] == entry["commit"]
    assert job["files"]["allocation.json"] == sha(BASE / arch / "allocation.json")
    assert prior["files"]["frontend.json"] == sha(BASE / arch / "frontend.json")
    assert data["patch_sha256"] == sha(BASE.parent / "bridge/vllm-new-empty.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    for field in ("backend", "torch", "tilelang", "target", "live_sha256", "clocks"):
        assert data[field] == previous[field]
    for field in ("launches", "profile", "cache_entries"):
        assert data["prefix"][field] == data["new_empty"][field] == previous["prefix"][field]
    checks = data["prefix"]["checks"]
    assert checks == data["new_empty"]["checks"] and len(checks) == 4
    assert data["result_sha256"] == [x["result_sha256"] for x in checks]
    assert data["independent_outputs"] == 16
    assert data["torch_empty_calls"] == {
        "case_0": 0, "case_1": 0, "case_2": 0, "case_3": 0,
        "subclass": 2, "strided_view": 2, "dtype": 2, "general_grid": 2,
    }
    changed = []
    assert len(previous["prefix"]["checks"]) == len(checks)
    for i, (a, b) in enumerate(zip(previous["prefix"]["checks"], checks)):
        assert a["input_sha256"] == b["input_sha256"]
        if a["result_sha256"] != b["result_sha256"]:
            changed.append(i)
    print("historical output digest changes", prior["cpu"], "->", job["cpu"], changed)
    if prior["cpu"] == job["cpu"]:
        assert not changed
    old_calls = previous["prefix"]["hot"]["diagnostic"]["samples"]
    requests = len(old_calls) // 2
    shape = sum(call["parts_ns"]["shape"] for call in old_calls) / (requests * 1000)
    print(arch, "prior frontend shape through output_shape", f"{shape:.3f} us/request")
    for name in ("prefix", "new_empty"):
        diagnostic = data[name]["diagnostic"]
        ns = diagnostic["allocation_ns"]
        assert len(ns) == 8 and min(ns) > 0
        sites = diagnostic["sites"]
        assert sites["begin"][:2] == sites["end"][:2] == ["fused_gdn_gating.py", "fused_gdn_gating_patch"]
        assert sites["begin"][2] < sites["end"][2]
        print(arch, name, f"diagnostic allocation {sum(ns)/4000:.3f} us/request")
    accepted = decision(arch, job, data, "new_empty")
    gates, totals, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gates)/sum(totals):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain new_empty" if all(decisions.values()) else "keep torch.empty")

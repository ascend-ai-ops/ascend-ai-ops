"""Verify the archived dtype experiment and apply the existing paired CPU rule."""
import json

from check import ARCHES, BASE, load, sha
from lookup import decision


def review(arch, index):
    data = load(arch, "dtype")
    entry = index[data["run"]]
    job = entry["jobs"][arch]
    assert data["arch"] == arch and data["commit"] == entry["commit"]
    assert job["files"]["dtype.json"] == sha(BASE / arch / "dtype.json")
    assert data["patch_sha256"] == sha(BASE.parent / "bridge/triton-dtype.patch")
    assert data["grid_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    prior = load(arch, "hotquery")
    previous = index[prior["run"]]["jobs"][arch]
    assert previous["files"]["hotquery.json"] == sha(BASE / arch / "hotquery.json")
    assert prior["prefix_sha256"] == sha(BASE.parent / "triton-prefix.patch")
    for key in ("torch", "backend", "tilelang", "target", "clocks", "live_sha256", "grid_sha256"):
        assert data[key] == prior[key]
    for field in ("launches", "cache_entries"):
        assert data["prefix"][field] == data["dtype"][field] == prior["prefix"][field]
    checks = data["prefix"]["checks"]
    assert checks == data["dtype"]["checks"] and len(checks) == 4
    assert data["result_sha256"] == [x["result_sha256"] for x in checks]
    assert data["independent_outputs"] == 16
    old = prior["prefix"]["checks"]
    assert [c["input_sha256"] for c in old] == [c["input_sha256"] for c in checks]
    changed = [i for i, (a, b) in enumerate(zip(old, checks)) if a["result_sha256"] != b["result_sha256"]]
    print("historical output digest changes", previous["cpu"], "->", job["cpu"], changed)
    if previous["cpu"] == job["cpu"]:
        assert not changed
    else:
        same_model = load(arch, "allocation")
        host = index[same_model["run"]]["jobs"][arch]
        assert host["cpu"] == job["cpu"]
        assert host["files"]["allocation.json"] == sha(BASE / arch / "allocation.json")
        assert same_model["prefix"]["checks"] == checks
        print(arch, "same-model inputs and outputs match", same_model["run"])
    guards = data["guards"]
    assert guards["dtypes"] == ["torch.float32", "torch.bfloat16"] * 2 + ["torch.bfloat16", "torch.float32"]
    assert guards["pointer_order"] == list(range(6)) and guards["pointer_exception"] == "ValueError"
    assert set(guards["rejected"]) == {"dtype", "const", "non_dtype", "kind", "bool", "raw_beta", "empty_cache"}
    for name, matcher in (("prefix", "native_match_tensor_prefix"), ("dtype", "native_match_dtype_prefix")):
        assert data[name]["profile"] == {matcher: 4, "compute_cache_key": 0}
        diag = data[name]["diagnostic"]
        sites = diag["sites"]
        assert sites["function"] == prior["sites"]["function"]
        if name == "prefix":
            assert sites["sha256"] == prior["sites"]["sha256"]
        else:
            assert sites["sha256"] == "2bf89197e84e9faf2ef48e1f39fc1b17b06675eba41ae02b5a9d05e3d26895b8"
        for site in ("native", "cache"):
            assert sites[site]["expression"] == prior["sites"][site]["expression"]
            assert sites[site]["offset"] == prior["sites"][site]["offset"]
        ns = diag["native_ns"]
        assert len(ns) == 8 and min(ns) > 0
        print(arch, name, f"native={sum(ns)/4000:.3f} us/request (diagnostic)")
    accepted = decision(arch, job, data, "dtype")
    gate, total, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gate)/sum(total):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain dtype reuse" if all(decisions.values()) else "keep original prefix")

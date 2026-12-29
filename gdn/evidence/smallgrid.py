"""Verify the two CPU artifacts and apply the original paired-window rule."""
import json

from check import ARCHES, BASE, load, sha
from lookup import decision


def review(arch, index):
    data, prior = load(arch, "smallgrid"), load(arch, "jitpath")
    for record, filename in ((data, "smallgrid.json"), (prior, "jitpath.json")):
        entry = index[record["run"]]
        assert record["arch"] == arch and record["commit"] == entry["commit"]
        assert entry["jobs"][arch]["files"][filename] == sha(BASE / arch / filename)
    job = index[data["run"]]["jobs"][arch]
    assert data["patch_sha256"] == sha(BASE.parent / "bridge/triton-smallgrid.patch")
    assert data["grid_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["prefix_sha256"] == sha(BASE.parent / "triton-prefix.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    for key in ("backend", "torch", "tilelang", "target", "live_sha256", "clocks", "grid_sha256", "prefix_sha256"):
        assert data[key] == prior[key]
    for key in ("launches", "cache_entries"):
        assert data["prefix"][key] == data["smallgrid"][key] == prior["prefix"][key]
    checks = data["prefix"]["checks"]
    assert checks == data["smallgrid"]["checks"] and len(checks) == 4
    assert data["result_sha256"] == [x["result_sha256"] for x in checks]
    assert data["independent_outputs"] == 16
    old = prior["prefix"]["checks"]
    assert [x["input_sha256"] for x in checks] == [x["input_sha256"] for x in old]
    changed = [i for i, (a, b) in enumerate(zip(old, checks)) if a["result_sha256"] != b["result_sha256"]]
    previous = index[prior["run"]]["jobs"][arch]["cpu"]
    print(arch, "historical output digest changes", previous, "->", job["cpu"], changed)
    if previous == job["cpu"]:
        assert not changed
    else:
        earlier = load(arch, "lookup")
        host = index[earlier["run"]]["jobs"][arch]
        assert host["cpu"] == job["cpu"]
        assert host["files"]["lookup.json"] == sha(BASE / arch / "lookup.json")
        assert earlier["prefix"]["checks"] == checks
        print(arch, "same-model inputs and outputs match", earlier["run"])
    assert data["reset_limits"] == [1, 1]
    ordinary = {"limit", "zero", "auto", "explicit"}
    assert set(data["routes"]) == ordinary | {"over", "negative", "bool", "subclass", "product", "list", "batch"}
    for label, (route, options) in data["routes"].items():
        assert route == ("ordinary" if label in ordinary else "fallback")
        expected = [["keep", 7]]
        if label in ("explicit", "batch"):
            expected.append(["block_batching_factor", 1 if label == "explicit" else 2])
        assert options == expected
    for name in ("prefix", "smallgrid"):
        assert data[name]["profile"] == dict(native_match_tensor_prefix=4, compute_cache_key=0)
        diag = data[name]["diagnostic"]
        for key in ("small_grid", "ordinary"):
            site = prior["sites"][key]
            assert diag["sites"][key] == [site[k] for k in ("file", "function", "first_line")]
        if name == "prefix":
            assert diag["source_sha256"] == prior["sites"]["small_grid"]["sha256"]
            assert diag["generator_calls"] > 0
        else:
            assert diag["source_sha256"] == "de1a34fbf44d0ace731b87058f514a3e850591069f54fa5ca8c303455acdcffe"
            assert diag["generator_calls"] == 0
        ns = diag["small_grid_ns"]
        assert len(ns) == 8 and min(ns) > 0
        print(arch, name, "generator events", diag["generator_calls"], f"diagnostic={sum(ns)/4000:.3f} us/request")
    accepted = decision(arch, job, data, "smallgrid")
    gate, total, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gate)/sum(total):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain unit-y check" if all(decisions.values()) else "keep original grid policy")

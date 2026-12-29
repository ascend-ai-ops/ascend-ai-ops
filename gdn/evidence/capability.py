"""Verify guarded class lookup against the archived, row-routed BF16 calls."""
import json
from statistics import median

from check import ARCHES, BASE, load, sha
from decode import split_gate
from lookup import decision


def review(arch, index):
    def verified(label):
        record = load(arch, label)
        entry = index[record["run"]]
        name = label + ".json"
        assert record["arch"] == arch and record["commit"] == entry["commit"]
        assert entry["jobs"][arch]["files"][name] == sha(BASE / arch / name)
        return record

    data, prior, query = map(verified, ("capability", "route", "hotquery"))
    job = index[data["run"]]["jobs"][arch]
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    assert data["patch_sha256"] == sha(BASE.parent / "bridge/triton-capability.patch")
    assert data["specialize_sha256"] == "d51b542546ed463b7fab48b7df620de03e9f08a91aba580fa95b20811cab52f9"
    assert data["prefix_sha256"] == sha(BASE.parent / "triton-prefix.patch")
    assert data["grid_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert data["route"]["decode_sha256"] == sha(BASE / arch / "decode.cc")
    assert data["route"]["source_sha256"] == sha(BASE.parent / "ascendc/route.cc")
    for key in ("archive_run", "source_sha256", "decode_sha256"):
        assert data["route"][key] == prior["route"][key]
    for key in ("torch", "backend", "tilelang", "target", "clocks", "live_sha256", "grid_sha256", "prefix_sha256"):
        assert data[key] == prior[key]
    a, b = data["prefix"], data["capability"]
    assert a["launches"] == b["launches"] == prior["route_launches"]
    assert a["cache_entries"] == b["cache_entries"] == 1
    assert a["checks"] == b["checks"] and len(a["checks"]) == 4
    assert data["result_sha256"] == [c["result_sha256"] for c in a["checks"]]
    assert data["independent_outputs"] == 16
    old = prior["prefix"]["checks"]
    assert [c["input_sha256"] for c in a["checks"]] == [c["input_sha256"] for c in old]
    previous = index[prior["run"]]["jobs"][arch]["cpu"]
    assert a["checks"] == old
    same_cpu = verified("smallgrid")
    assert index[same_cpu["run"]]["jobs"][arch]["cpu"] == job["cpu"]
    assert a["checks"] == same_cpu["prefix"]["checks"]
    print(arch, previous, "->", job["cpu"], "historical output matches",
          [x == y for x, y in zip(a["checks"], old)])
    guard = data["guards"]
    assert guard["hits"] == 6 and guard["pointer_order"] == list(range(6))
    assert guard["pointer_exception"] == "ValueError"
    assert guard["rejected"] == ["empty_cache", "dtype", "bool", "raw_beta"]
    for mode in ("instance", "dictionary", "class"):
        assert guard["mutation"][mode] == ["ptr0", "fallback1"]
    assert guard["mutation"]["property"] == ["read", "ptr0", "read", "fallback1"]
    for path, matcher, digest in (
            (a, "native_match_tensor_prefix", query["sites"]["sha256"]),
            (b, "native_match_capability", "dd283230a7049e7d7856d6278a99a702514c5287608082b1a3ecc4e24779566b")):
        assert path["profile"] == {matcher: 4, "compute_cache_key": 0}
        diag = path["diagnostic"]
        sites = diag["sites"]
        assert sites["sha256"] == digest and sites["function"] == query["sites"]["function"]
        for site in ("native", "cache"):
            for field in ("expression", "offset"):
                assert sites[site][field] == query["sites"][site][field]
        ns = diag["native_ns"]
        assert len(ns) == 8 and min(ns) > 0
        print(f"{matcher} diagnostic us/request prefill={sum(ns[::2])/4000:.3f} "
              f"decode={sum(ns[1::2])/4000:.3f} total={sum(ns)/4000:.3f}")
    accepted = decision(arch, job, data, "capability")
    split_gate(data["pairs"], "capability")
    gate, total, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gate)/sum(total):.3%}")
    for name in ("prefix", "capability"):
        for i in (0, 2):
            consume = [(p[name][i][1] - p[name][i][0]) / (data["cycles"] * 1e6) for p in data["pairs"]]
            print(name, (64, 17)[i // 2], "prefill consumption ms min/median/max",
                  *(f"{f(consume):.3f}" for f in (min, median, max)))
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain guarded lookup" if all(decisions.values()) else "retain original lookup")

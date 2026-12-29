"""Recompute exclusive warm-hit intervals from the two archived CPU traces."""
import json

from check import ARCHES, BASE, load, sha


PYTHON = ("guards", "arguments", "result")
HIT = (*PYTHON, "native", "cache")


def report(arch, index):
    data = load(arch, "hotquery")
    entry = index[data["run"]]
    job = entry["jobs"][arch]
    assert data["arch"] == arch and data["commit"] == entry["commit"]
    assert job["files"]["hotquery.json"] == sha(BASE / arch / "hotquery.json")
    assert data["prefix_sha256"] == sha(BASE.parent / "triton-prefix.patch")
    assert data["grid_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    sites = data["sites"]
    assert sites["file"] == "block_batching.py" and sites["function"] == "_make_warm_binding.<locals>.lookup"
    assert sites["sha256"] == "4264de1a55ba81171afbabbb03808f929454dc48414c3ed9d9f5a749bed7ee2b"
    assert sites["native"]["line"] == 366 and sites["cache"]["line"] == 383
    assert 1 < sites["native"]["offset"] < sites["cache"]["offset"]
    prior = load(arch, "dispatch")
    previous = index[prior["run"]]["jobs"][arch]
    assert previous["files"]["dispatch.json"] == sha(BASE / arch / "dispatch.json")
    for key in ("torch", "backend", "tilelang", "target", "clocks", "live_sha256", "grid_sha256"):
        assert data[key] == prior[key]
    path = data["prefix"]
    for key in ("launches", "cache_entries"):
        assert path[key] == prior["prefix"][key]
    assert path["profile"] == dict(native_match_tensor_prefix=4, compute_cache_key=0, native_specialize_impl=3)
    checks, old = path["checks"], prior["prefix"]["checks"]
    assert len(checks) == 4 and [x["input_sha256"] for x in checks] == [x["input_sha256"] for x in old]
    changed = [i for i, (a, b) in enumerate(zip(checks, old)) if a["result_sha256"] != b["result_sha256"]]
    print(arch, job["cpu"], data["run"], path["profile"])
    print("output digest changes from", previous["cpu"], changed)
    if previous["cpu"] == job["cpu"]:
        assert not changed

    for mode in ("diagnostic", "unprobed"):
        window = path["hot"][mode]
        assert window["result_sha256"] == [x["result_sha256"] for x in checks]
        calls = window["samples"]
        assert [x["case"] for x in calls] == [0, 1, 2, 3] * 5
        for x in calls:
            assert 0 < x["gate_ns"] < x["total_ns"] and x["wall_ns"] > 0
            if mode == "unprobed":
                assert "parts_ns" not in x
                continue
            p = x["parts_ns"]
            assert set(p) == {*HIT, "before_lookup", "after_lookup", "consume"} and min(p.values()) > 0
            assert sum(p.values()) == x["total_ns"] and x["total_ns"] - p["consume"] == x["gate_ns"]
        for label, cases in (("64+1", (0, 1)), ("17+1", (2, 3)), ("mix", range(4))):
            subset = [x for x in calls if x["case"] in cases]
            scale = len(subset) // 2 * 1000
            gate, total, wall = (sum(x[key] for x in subset) for key in ("gate_ns", "total_ns", "wall_ns"))
            print(mode, label, f"us/request gate={gate/scale:.3f} ({gate/total:.3%}) "
                  f"consume={(total-gate)/scale:.3f} total={total/scale:.3f} wall={wall/scale:.3f}")
            if mode == "diagnostic":
                parts = {k: sum(x["parts_ns"][k] for x in subset) for k in HIT}
                hit = sum(parts.values())
                python = sum(parts[k] for k in PYTHON)
                print(f"  lookup={hit/scale:.3f} ({hit/gate:.2%} gate) "
                      f"python={python/scale:.3f} ({python/hit:.2%} hit)")
                for k in ("before_lookup", "after_lookup"):
                    print(f"  {k}={sum(x['parts_ns'][k] for x in subset)/scale:.3f}")
                for k, value in parts.items():
                    print(f"  {k}={value/scale:.3f} ({value/hit:.2%} hit)")
        for i in range(0, len(calls), 4):
            consume = sum(x["total_ns"] - x["gate_ns"] for x in calls[i:i+4]) / 2e6
            print(f"  round={i//4+1} consume={consume:.3f} ms", end="")
            if mode == "diagnostic":
                parts = {k: sum(x["parts_ns"][k] for x in calls[i:i+4]) / 2000 for k in HIT}
                print(f" python={sum(parts[k] for k in PYTHON):.3f} arguments={parts['arguments']:.3f} "
                      f"native={parts['native']:.3f} cache={parts['cache']:.3f} us", end="")
            print()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    for arch in ARCHES:
        report(arch, index)

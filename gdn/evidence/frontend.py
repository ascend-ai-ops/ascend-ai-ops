"""Reconstruct BF16 frontend CPU intervals without loading the compiler or torch."""
import json

from check import ARCHES, BASE, load, sha


GROUPS = {
    "fixture": ("invoke",),
    "shape_grid": ("shape", "grid"),
    "outputs": ("alloc_g", "alloc_beta"),
    "dispatch": ("dispatch",),
    "options": ("debug", "instrumentation"),
    "mock_driver": ("device", "stream"),
    "hooks_and_cache": ("hooks_and_cache",),
}


def report(arch, index):
    data = load(arch, "frontend")
    entry = index[data["run"]]
    job = entry["jobs"][arch]
    assert sha(BASE / arch / "frontend.json") == job["files"]["frontend.json"]
    assert data["commit"] == entry["commit"] and data["arch"] == arch
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    previous = load(arch, "timing")
    prior = index[previous["run"]]["jobs"][arch]
    assert sha(BASE / arch / "timing.json") == prior["files"]["timing.json"]
    for field in ("backend", "target", "torch", "tilelang", "clocks"):
        assert data[field] == previous[field]
    prefix = data["prefix"]
    for field in ("launches", "cache_entries", "profile"):
        assert prefix[field] == previous["prefix"][field]
    # Compare every input across runs. Different CPUs can use different math
    # implementations, so expose cross-model digest changes separately from
    # the required within-run reference and byte-for-byte window checks.
    old = previous["prefix"]["checks"]
    assert len(prefix["checks"]) == len(old) == 4
    changed = []
    for i, (a, b) in enumerate(zip(old, prefix["checks"])):
        assert a["input_sha256"] == b["input_sha256"]
        if a["result_sha256"] != b["result_sha256"]:
            changed.append(i)
    print("historical output digest changes", prior["cpu"], "->", job["cpu"], changed)
    if job["cpu"] == prior["cpu"]:
        assert not changed
    sites = [key for group in GROUPS.values() for key in group]
    assert len(sites) == len(set(sites)) == len(data["sites"]) and set(sites) == set(data["sites"])
    print(arch, job["cpu"], data["run"], "us/request")
    for mode in ("diagnostic", "unprobed"):
        window = prefix["hot"][mode]
        assert window["result_sha256"] == [x["result_sha256"] for x in prefix["checks"]]
        calls = window["samples"]
        assert [x["case"] for x in calls] == [0, 1, 2, 3] * 5
        for x in calls:
            assert 0 < x["gate_ns"] < x["total_ns"] and x["wall_ns"] > 0
            if mode == "diagnostic":
                parts = x["parts_ns"]
                assert set(parts) == set(sites) | {"backend_to_return", "consume"}
                assert min(parts.values()) >= 0 and sum(parts.values()) == x["total_ns"]
                assert x["total_ns"] - parts["consume"] == x["gate_ns"]
            else:
                assert "parts_ns" not in x
        for i in range(0, len(calls), 4):
            cycle = calls[i:i+4]
            gate = sum(x["gate_ns"] for x in cycle) / 2000
            print(f"{mode} round {i//4+1} gate={gate:.3f}", end="")
            if mode == "diagnostic":
                output = sum(x["parts_ns"]["alloc_g"] + x["parts_ns"]["alloc_beta"] for x in cycle)
                dispatch = sum(x["parts_ns"]["dispatch"] for x in cycle)
                print(f" outputs={output/2000:.3f} dispatch={dispatch/2000:.3f}", end="")
            print()
        for rows, cases in (("64+1", (0, 1)), ("17+1", (2, 3)), ("mix", range(4))):
            samples = [x for x in calls if x["case"] in cases]
            unit = len(samples) // 2 * 1000
            gate, total, wall = (sum(x[k] for x in samples) for k in ("gate_ns", "total_ns", "wall_ns"))
            print(f"{mode} {rows} gate={gate/unit:.3f} total={total/unit:.3f} wall={wall/unit:.3f}")
            if mode == "diagnostic":
                ns = {key: sum(x["parts_ns"][key] for x in samples) for key in sites}
                front = sum(ns.values())
                print(f"  frontend={front/unit:.3f} ({front/gate:.2%} gate, {front/total:.3%} total)")
                for group, keys in GROUPS.items():
                    value = sum(ns[k] for k in keys)
                    print(f"  {group:16s} {value/unit:7.3f} {value/front:6.2%}")
                if rows == "mix":
                    print("  by site", {k: round(ns[k]/unit, 3) for k in data["sites"]})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    for arch in ARCHES:
        report(arch, index)

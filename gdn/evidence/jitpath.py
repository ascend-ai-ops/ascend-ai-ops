"""Audit the archived JIT handoffs and recompute request costs without a rerun."""
import json

from check import ARCHES, BASE, load, sha


BEFORE = ("small_grid", "ordinary")
AFTER = ("post_hit", "submit")
OUTSIDE = BEFORE + AFTER
PARTS = ("frontend", *BEFORE, "lookup", "post_hit", "mock_metadata", "submit", "target_to_return", "consume")


def summarize(calls, mode, label):
    unit = len(calls) // 2 * 1000
    gate, total, wall = (sum(x[k] for x in calls) for k in ("gate_ns", "total_ns", "wall_ns"))
    print(f"{mode} {label} us/request gate={gate/unit:.3f} ({gate/total:.3%}) "
          f"consume={(total-gate)/unit:.3f} total={total/unit:.3f} wall={wall/unit:.3f}")
    if mode == "diagnostic":
        parts = {k: sum(x["parts_ns"][k] for x in calls) for k in PARTS}
        before, after = (sum(parts[k] for k in group) for group in (BEFORE, AFTER))
        outside = before + after
        print(f"  before={before/unit:.3f} ({before/outside:.2%}) after={after/unit:.3f} "
              f"outside={outside/unit:.3f} ({outside/gate:.2%} gate, {outside/total:.4%} total)")
        for k, value in parts.items():
            share = f" ({value/outside:.2%} outside)" if k in OUTSIDE else ""
            if k != "consume":
                share += f" ({value/gate:.2%} gate)"
            print(f"  {k}={value/unit:.3f}{share}")


def report(arch, index):
    data, prior = load(arch, "jitpath"), load(arch, "dtype")
    for record, name in ((data, "jitpath.json"), (prior, "dtype.json")):
        entry = index[record["run"]]
        assert record["arch"] == arch and record["commit"] == entry["commit"]
        assert sha(BASE / arch / name) == entry["jobs"][arch]["files"][name]
    cpu, previous = (index[x["run"]]["jobs"][arch]["cpu"] for x in (data, prior))
    assert data["prefix_sha256"] == sha(BASE.parent / "triton-prefix.patch")
    assert data["grid_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    assert data["vector_cores"] == 48
    sites = data["sites"]
    pins = json.loads((BASE.parent / "sources.json").read_text())["triton"]["sha256"]
    assert sites["small_grid"]["sha256"] == sites["ordinary"]["sha256"] == pins[
        "third_party/ascend/backend/block_batching.py"]
    assert sites["lookup"]["sha256"] == load(arch, "hotquery")["sites"]["sha256"]
    assert sites["mock_metadata"]["sha256"] == sha(BASE.parent / "bridge/join.py")
    assert sites["target"]["sha256"] == sha(BASE.parent / "bridge/timing.py")
    for key in ("torch", "backend", "tilelang", "target", "clocks", "live_sha256", "grid_sha256"):
        assert data[key] == prior[key]
    path = data["prefix"]
    for key in ("launches", "cache_entries"):
        assert path[key] == prior["prefix"][key]
    assert path["profile"] == dict(native_match_tensor_prefix=4, compute_cache_key=0, native_specialize_impl=3)
    checks, old = path["checks"], prior["prefix"]["checks"]
    assert len(checks) == 4 and [x["input_sha256"] for x in checks] == [x["input_sha256"] for x in old]
    changed = [i for i, (a, b) in enumerate(zip(checks, old)) if a["result_sha256"] != b["result_sha256"]]
    print(arch, cpu, data["run"], "output digest changes from", previous, changed)
    if cpu == previous:
        assert not changed
    for mode in ("diagnostic", "unprobed"):
        window = path["hot"][mode]
        assert window["result_sha256"] == [x["result_sha256"] for x in checks]
        calls = window["samples"]
        assert [x["case"] for x in calls] == [0, 1, 2, 3] * 5
        for x in calls:
            assert 0 < x["gate_ns"] < x["total_ns"] and x["wall_ns"] > 0
            if mode == "diagnostic":
                p = x["parts_ns"]
                assert set(p) == set(PARTS) and min(p.values()) > 0
                assert sum(p.values()) == x["total_ns"] == x["gate_ns"] + p["consume"]
            else:
                assert "parts_ns" not in x
        for label, cases in (("64+1", (0, 1)), ("17+1", (2, 3)), ("mix", range(4))):
            summarize([x for x in calls if x["case"] in cases], mode, label)
        for i, rows in enumerate((64, 1, 17, 1)):
            values = [(x["total_ns"] - x["gate_ns"]) / 1e6 for x in calls[i::4]]
            print(f"  step={i} rows={rows} consume={sum(values)/len(values):.3f} ms "
                  f"range={min(values):.3f}..{max(values):.3f}")
        for i in range(0, len(calls), 4):
            pair = calls[i:i+4]
            consume = sum(x["total_ns"] - x["gate_ns"] for x in pair) / 2e6
            print(f"  round={i//4+1} consume={consume:.3f} ms", end="")
            if mode == "diagnostic":
                for k in OUTSIDE:
                    print(f" {k}={sum(x['parts_ns'][k] for x in pair)/2000:.4f}", end="")
            print()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    for arch in ARCHES:
        report(arch, index)

"""Read only the retained GitHub artifacts. No model, compiler or timing run."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

BASE = Path(__file__).resolve().parent
ARCHES = ("aarch64", "x86_64")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(arch, name):
    return json.loads((BASE / arch / (name + ".json")).read_text())


def timing(arch, run_id, commit):
    data = load(arch, "timing")
    join = load(arch, "join")
    assert (data["arch"], data["run"], data["commit"]) == (arch, run_id, commit)
    assert data["live_sha256"] == join["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert data["backend"] == join["backend"] and data["target"] == "Ascend910B2"
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    for variant in ("stock", "prefix"):
        path = data[variant]
        for key in ("launches", "checks", "profile", "cache_entries"):
            assert path[key] == join[variant][key], (arch, variant, key)
        for mode in ("diagnostic", "unprobed"):
            window = path["hot"][mode]
            assert window["result_sha256"] == [x["result_sha256"] for x in path["checks"]]
            calls = window["samples"]
            assert [x["case"] for x in calls] == [0, 1, 2, 3] * 5
            for x in calls:
                assert 0 < x["gate_ns"] < x["total_ns"] and x["wall_ns"] > 0
                if mode == "diagnostic":
                    parts = x["parts_ns"]
                    assert min(parts.values()) >= 0 and sum(parts.values()) == x["total_ns"]
                    assert x["gate_ns"] == x["total_ns"] - parts["consume"]
                    if variant == "stock":
                        assert parts["binder"] > 0 and parts["key"] > 0 and not parts["lookup"]
                    else:
                        assert parts["lookup"] > 0 and not parts["binder"] and not parts["key"]
                else:
                    assert "parts_ns" not in x
            for label, indices in (("64+1", (0, 1)), ("17+1", (2, 3)), ("mix", range(4))):
                subset = [x for x in calls if x["case"] in indices]
                requests = len(subset) // 2
                gate, total, wall = (sum(x[k] for x in subset) for k in ("gate_ns", "total_ns", "wall_ns"))
                unit = requests * 1000
                print(f"{arch} {variant} {mode} {label} us/request "
                      f"gate={gate/unit:.3f} ({gate/total:.4%}) consume={(total-gate)/unit:.3f} "
                      f"total={total/unit:.3f} wall={wall/unit:.3f}")
                if mode == "diagnostic" and label == "mix":
                    for key in subset[0]["parts_ns"]:
                        ns = sum(x["parts_ns"][key] for x in subset)
                        share = f"{ns/gate:.2%} gate" if key != "consume" else ""
                        print(f"  {key:12s} {ns/unit:10.3f} us {ns/total:.5%} total {share}")


def check(timing_only=False):
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    timed = set()
    for run_id, run in json.loads((BASE / "index.json").read_text()).items():
        assert set(run["jobs"]) == set(ARCHES)
        for arch, job in run["jobs"].items():
            for filename, digest in job["files"].items():
                if timing_only and filename not in ("join.json", "timing.json"):
                    continue
                assert sha(BASE / arch / filename) == digest, filename
                if filename == "timing.json":
                    timing(arch, run_id, run["commit"])
                    timed.add(arch)
    assert timed == set(ARCHES)
    if timing_only:
        return

    for arch in ARCHES:
        grids = load(arch, "grid")
        assert sha(BASE.parent / "ascend-grid.patch") == grids["patch_sha256"]
        assert all(c["bitwise_equal"] for c in grids["cases"])
        assert sha(BASE.parent / "tilelang-tasks.patch") == load(arch, "tasks")["patch_sha256"]
        generated = load(arch, "ascendc")
        assert generated["patch_sha256"] == load(arch, "tasks")["patch_sha256"]
        assert generated["broadcast_patch_sha256"] == sha(BASE.parent / "ascendc/tilelang-broadcast.patch")
        assert generated["live_patch_sha256"] == sha(BASE.parent / "ascendc/tilelang-live-grid.patch")
        replay = load(arch, "replay")
        assert {k: generated[k]["sha256"] for k in replay["variants"]} == replay["variants"]
        join = load(arch, "join")
        assert join["live_sha256"] == replay["variants"]["live"] == sha(BASE.parent / "bridge" / arch / "live.cc")
        for field in ("launches", "checks"):
            assert join["prefix"][field] == join["stock"][field]
        assert [item["stream"] for item in join["prefix"]["launches"]] == [17, 23, 23, 17]
        assert join["prefix"]["profile"] == dict(native_match_tensor_prefix=4, compute_cache_key=0)
        assert join["stock"]["profile"] == dict(native_match_tensor_prefix=0, compute_cache_key=4)
        for i, case in enumerate(replay["cases"]):
            for j, name in enumerate(("prefill", "decode")):
                stage = case[name]
                assert stage["bitwise_equal"] and max(stage["max_abs"].values()) < 3e-6
                for key in ("input_sha256", "result_sha256"):
                    assert join["prefix"]["checks"][2 * i + j][key] == stage[key]
        assert all(c["bitwise_equal"] for c in replay["boundary"])

        host = load(arch, "host")["parameter"]
        simd = load(arch, "vector")
        assert sha(BASE.parent / "gate_math.cc") == simd["source_sha256"]
        assert host["checks"] == simd["checks"]["original"]
        assert [c["input_sha256"] for c in grids["cases"][:2]] == [c["input_sha256"] for c in host["checks"]]
        for results, before, after, stat in ((host, "stock", "prefix", "cpu_ns"),
                                             (simd, "original", "simd", "original_to_simd_cpu_ns")):
            pairs = [(w[before]["cpu_ns"], w[after]["cpu_ns"]) for w in results["runs"]]
            gain = median(1 - b / a for a, b in pairs)
            assert abs(gain - results["paired"][stat]["fraction"]) < 1e-12
            assert sum(a > b for a, b in pairs) == results["paired"][stat]["wins"]
            print(f"{arch:8s} {before} -> {after}: {gain:.2%} ({len(pairs)} pairs)")

    for name in ("copy", "tasks"):
        assert load(ARCHES[0], name)["cases"] == load(ARCHES[1], name)["cases"]
    for name in ("grid-only-lower", "lower"):
        a, b = (load(arch, name)["variants"] for arch in ARCHES)
        assert {k: v["adapter_sha256"] for k, v in a.items()} == {k: v["adapter_sha256"] for k, v in b.items()}
    x, y = (load(arch, "replay") for arch in ARCHES)
    assert x["reserved_vs_live_blocks"] == y["reserved_vs_live_blocks"]
    assert x["boundary"] == y["boundary"]
    left, right = x["cases"], y["cases"]
    assert len(left) == len(right) == 2
    for a, b in zip(left, right):
        for stage in ("prefill", "decode"):
            for key in ("rows", "input_sha256", "counters"):
                assert a[stage][key] == b[stage][key]


if __name__ == "__main__":
    check(sys.argv[1:] == ["--timing"])

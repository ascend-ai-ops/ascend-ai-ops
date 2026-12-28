"""Read only the retained GitHub artifacts. No model, compiler or timing run."""
import hashlib
import json
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
ARCHES = ("aarch64", "x86_64")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(arch, name):
    return json.loads((BASE / arch / (name + ".json")).read_text())


def check():
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    for run in json.loads((BASE / "index.json").read_text()).values():
        assert set(run["jobs"]) == set(ARCHES)
        for arch, job in run["jobs"].items():
            for filename, digest in job["files"].items():
                assert sha(BASE / arch / filename) == digest, filename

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
    check()

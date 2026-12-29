"""Recompute the ordered lookup decision from the archived paired windows only."""
import json
from statistics import median

from check import ARCHES, BASE, load, sha


def review(arch, index):
    data = load(arch, "lookup")
    entry = index[data["run"]]
    job = entry["jobs"][arch]
    assert job["files"]["lookup.json"] == sha(BASE / arch / "lookup.json")
    assert data["arch"] == arch and data["commit"] == entry["commit"]
    assert data["patch_sha256"] == sha(BASE.parent / "bridge/triton-lookup.patch")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    previous = load(arch, "timing")
    for field in ("backend", "torch", "tilelang", "target", "live_sha256", "clocks"):
        assert data[field] == previous[field]
    for field in ("launches", "checks", "cache_entries"):
        assert data["prefix"][field] == data["ordered"][field] == previous["prefix"][field]
    assert data["prefix"]["profile"] == dict(native_match_tensor_prefix=4, compute_cache_key=0)
    assert data["ordered"]["profile"] == dict(native_match_ordered=4, compute_cache_key=0)
    assert data["result_sha256"] == [x["result_sha256"] for x in data["prefix"]["checks"]]

    return decision(arch, job, data, "ordered")


def decision(arch, job, data, candidate):
    paths = ["prefix", candidate]
    pairs = data["pairs"]
    assert len(pairs) == 12 and data["cycles"] == 4
    assert data["columns"] == ["gate_ns", "total_ns", "wall_ns"]
    for i, pair in enumerate(pairs):
        assert pair["order"] == (paths[::-1] if i % 2 else paths)
        for name in paths:
            assert len(pair[name]) == 4
            assert all(0 < gate < total and wall > 0 for gate, total, wall in pair[name])

    print(arch, job["cpu"], data["run"], "us/request")
    accepted = True
    for case, indices in (("64+1", (0, 1)), ("17+1", (2, 3)), ("mix", range(4))):
        divisor = data["cycles"] * len(indices) // 2 * 1000
        for col, metric in enumerate(("gate", "total", "wall", "consume")):
            def amount(rows):
                return sum(rows[j][1] - rows[j][0] if metric == "consume" else rows[j][col] for j in indices)
            windows = [[amount(pair[path]) for path in paths] for pair in pairs]
            before, after = (median(values) / divisor for values in zip(*windows))
            savings = [(a - b) / divisor for a, b in windows]
            gain = median(savings)
            relative = median(1 - b / a for a, b in windows)
            wins = sum(s > 0 for s in savings)
            ab, ba = median(savings[::2]), median(savings[1::2])
            print(f"{case:4} {metric:7} {before:.3f} -> {after:.3f} paired={gain:+.3f} ({relative:+.3%}) "
                  f"wins={wins}/12 AB={ab:+.3f} BA={ba:+.3f}")
            if case == "mix" and metric == "gate":
                accepted &= min(gain, ab, ba) > 0 and wins >= 9
            if case == "mix" and metric == "total":
                accepted &= gain >= 0
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain ordered" if all(decisions.values()) else "keep prefix")

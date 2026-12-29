"""Recompute the single-row experiment from the emitted sources and CPU windows."""
import json
import re
from statistics import median

from active import diagnostic
from check import ARCHES, BASE, load, sha
from lookup import decision


def check_branch(before, after):
    # Only the arithmetic region may change. This also pins both GM loops,
    # scratch views, flag pairs, block assignment and host launch verbatim.
    first = "        AscendC::Cast(x_ub[0], a_half_ub[0]"
    barrier = "        AscendC::PipeBarrier<PIPE_ALL>();"
    head, body = before.split(first)
    math, tail = (first + body).split(barrier, 1)
    assert after.startswith(head) and after.endswith(barrier + tail)
    region = after[len(head):-len(barrier + tail)]
    pad = [f"tl::ascend::copy_ub_to_ub<bfloat16_t, bfloat16_t, 32>({v}[32], {v}[0], 1, 32, 32, 1, 32, 32);"
           for v in ("a_half_ub", "b_half_ub")]
    assert math.count(", 1024);") == 17
    short = math.replace(", 1024);", ", 64);")
    expected = "\n".join([barrier, "if (num_batches == 1) {", *pad, "AscendC::PipeBarrier<PIPE_V>();",
                          short, "} else {", math, "}", barrier])
    assert region.split() == expected.split()
    return re.findall(r"AscendC::(\w+)\(", math)


def generated(arch, data, job):
    manifest = load(arch, "ascendc")
    item, live = data["decode"], manifest["live"]
    assert item["version"] == manifest["version"] == data["tilelang"]
    assert item["release"] == manifest["release"]
    assert item["kernel_sha256"] == "ae29d5bbb906b69967817c3523b54698114b4056d96afe6e26061827cd0c4e33"
    patches = ("tilelang-tasks", "ascendc/tilelang-broadcast", "ascendc/tilelang-live-grid",
               "ascendc/tilelang-decode")
    assert item["patches"] == {p: sha(BASE.parent / (p + ".patch")) for p in patches}
    for key in ("launch", "capacity", "ratio_1_2", "sub_block", "divides_block",
                "broadcast_sites", "broadcast_tmp", "bf16_tiles"):
        assert item[key] == live[key]
    original, candidate = BASE.parent / "bridge" / arch / "live.cc", BASE / arch / "decode.cc"
    assert sha(original) == data["live_sha256"] == live["sha256"]
    assert sha(candidate) == job["files"]["decode.cc"] == item["sha256"]
    assert live["row_copy_sites"] == 0 and item["row_copy_sites"] == 2
    ops = check_branch(original.read_text(), candidate.read_text())
    print(arch, "same host launch, short and full vector ops", ops)


def split_gate(pairs, candidate="decode"):
    # Both decode steps have the same count as their respective prefills.
    for label, cases in (("64", (0,)), ("17", (2,)), ("prefill", (0, 2)), ("decode", (1, 3))):
        windows = [[sum(pair[path][i][0] for i in cases) for path in ("prefix", candidate)] for pair in pairs]
        divisor = 4000 * len(cases)
        before, after = [median(row) / divisor for row in zip(*windows)]
        savings = [(a - b) / divisor for a, b in windows]
        print(f"{label} unprobed us/request {before:.3f} -> {after:.3f} paired={median(savings):+.3f} "
              f"wins={sum(x > 0 for x in savings)}/12 AB={median(savings[::2]):+.3f} BA={median(savings[1::2]):+.3f}")


def review(arch, index):
    data, prior = load(arch, "decode"), load(arch, "active")
    for record, filename in ((data, "decode.json"), (prior, "active.json")):
        entry = index[record["run"]]
        assert record["arch"] == arch and record["commit"] == entry["commit"]
        assert entry["jobs"][arch]["files"][filename] == sha(BASE / arch / filename)
    job = index[data["run"]]["jobs"][arch]
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    assert data["grid_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["prefix_sha256"] == sha(BASE.parent / "triton-prefix.patch")
    for key in ("torch", "backend", "tilelang", "target", "clocks", "live_sha256", "grid_sha256", "prefix_sha256"):
        assert data[key] == prior[key]
    generated(arch, data, job)
    base = data["prefix"]
    for key in ("profile", "launches", "cache_entries"):
        assert base[key] == prior["prefix"][key]
    checks = base["checks"]
    assert len(checks) == 4 and checks == prior["prefix"]["checks"]
    assert data["result_sha256"] == [c["result_sha256"] for c in checks] and data["independent_outputs"] == 16
    assert [c["rows"] for c in base["launches"]] == [64, 1, 17, 1]
    assert len(data["decode_launches"]) == len(base["launches"]) == 4
    for a, b in zip(base["launches"], data["decode_launches"]):
        assert a == dict(b, counters=a["counters"])
        assert a["counters"][:3] == [0, 4, 4]
        assert b["counters"][:3] == [2 if a["rows"] == 1 else 0, 4, 4]
        assert b["counters"][3] - a["counters"][3] == {1: 3, 17: 2, 64: 4}[a["rows"]]
        print(a["rows"], a["counters"], "->", b["counters"])
    edge = data["boundary"]
    assert (edge["rows"], edge["blocks"]) == (3073, 25)
    assert edge["result_sha256"] == prior["boundary"]["result_sha256"]
    assert edge["counters"]["decode"][3] - edge["counters"]["prefix"][3] == 2 * 97
    for name in ("prefix", "decode"):
        assert edge["counters"][name][:3] == [0, 100, 148]
        diagnostic(name, data["diagnostic"][name])
    print(edge)
    accepted = decision(arch, job, data, "decode")
    split_gate(data["pairs"])
    gate, total, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gate)/sum(total):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain decode body" if all(decisions.values()) else "keep live body")

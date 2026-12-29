"""Audit the guarded TileLang body and recompute the paired CPU decision offline."""
import json
import re

from check import ARCHES, BASE, load, sha
from lookup import decision


def generated(arch, data, job):
    manifest = load(arch, "ascendc")
    active, live = data["active"], manifest["live"]
    assert active["version"] == manifest["version"] == data["tilelang"]
    assert active["release"] == manifest["release"]
    assert active["kernel_sha256"] == "945be37c00e53d5f43e1569190e9830e3626597652aceef8ffadf515b4b7589b"
    for name in ("tilelang-tasks", "ascendc/tilelang-broadcast", "ascendc/tilelang-live-grid",
                 "ascendc/tilelang-active"):
        assert active["patches"][name] == sha(BASE.parent / (name + ".patch"))
    for key in ("launch", "capacity", "ratio_1_2", "sub_block", "divides_block", "row_copy_sites",
                "broadcast_sites", "broadcast_tmp", "bf16_tiles"):
        assert active[key] == live[key]
    original = BASE.parent / "bridge" / arch / "live.cc"
    candidate = BASE / arch / "active.cc"
    assert data["live_sha256"] == live["sha256"] == sha(original)
    assert active["sha256"] == job["files"]["active.cc"] == sha(candidate)
    before, after = original.read_text(), candidate.read_text()
    # The only changed region must be the weight preamble. The original
    # chunk loop, including the host launcher that follows it, is byte-identical.
    first, last = "tl::ascend::copy_gm_to_ub<float", "      int32_t condval_1;"
    head, body = before.split(first, 1)
    preamble, tail = (first + body).split(last, 1)
    guard = after[len(head):].split(last, 1)[0]
    assert after.startswith(head) and after.endswith(last + tail)
    barrier = "AscendC::PipeBarrier<PIPE_ALL>();"
    assert guard.count(barrier) == 2 and guard.strip().startswith(barrier) and guard.strip().endswith(barrier)
    inner = guard.split("{", 1)[1].rsplit("}", 1)[0]
    assert inner.split() == preamble.split()
    events = r"AscendC::(SetFlag|WaitFlag)<AscendC::HardEvent::(\w+)>\((\d+)\)"
    order = re.findall(events, before)
    assert len(order) == 6 and re.findall(events, after) == order
    print(arch, "unchanged host launcher and explicit event sites", order)


def diagnostic(name, sample):
    rows, clocks = sample["rows"], sample["replay_ns"]
    assert len(rows) == 4 and len(clocks) == 8 and min(clocks) > 0
    replay = [a + b for a, b in zip(clocks[:4], clocks[4:])]
    assert all(0 < r < gate < total and wall > 0 for r, (gate, total, wall) in zip(replay, rows))
    decode = sum(replay[1::2])
    print(f"{name} decode replay={decode/4000:.3f} us/request ({decode/sum(replay):.2%} of replay)")
    for label, cases in (("64+1", (0, 1)), ("17+1", (2, 3)), ("mix", range(4))):
        unit = 1000 * len(cases)  # two cycles, two calls per request
        gate = sum(rows[i][0] for i in cases)
        ns = sum(replay[i] for i in cases)
        print(f"{name} {label} diagnostic us/request gate={gate/unit:.3f} "
              f"replay={ns/unit:.3f} ({ns/gate:.2%}) remainder={(gate-ns)/unit:.3f}")


def review(arch, index):
    data, prior = load(arch, "active"), load(arch, "smallgrid")
    for item, name in ((data, "active.json"), (prior, "smallgrid.json")):
        entry = index[item["run"]]
        assert item["arch"] == arch and item["commit"] == entry["commit"]
        assert entry["jobs"][arch]["files"][name] == sha(BASE / arch / name)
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
    checks, old = base["checks"], prior["prefix"]["checks"]
    assert len(checks) == 4 and [c["input_sha256"] for c in checks] == [c["input_sha256"] for c in old]
    assert data["result_sha256"] == [c["result_sha256"] for c in checks] and data["independent_outputs"] == 16
    changed = [i for i, (a, b) in enumerate(zip(checks, old)) if a["result_sha256"] != b["result_sha256"]]
    previous = index[prior["run"]]["jobs"][arch]["cpu"]
    print("historical output digest changes", previous, "->", job["cpu"], changed)
    if previous == job["cpu"]:
        assert not changed
    else:
        other = load(arch, "jitpath")
        host = index[other["run"]]["jobs"][arch]
        assert host["files"]["jitpath.json"] == sha(BASE / arch / "jitpath.json")
        assert other["prefix"]["checks"] == checks
        print("earlier digest match", other["run"], host["cpu"])
    assert len(data["active_launches"]) == len(base["launches"]) == 4
    for a, b in zip(base["launches"], data["active_launches"]):
        assert a == dict(b, counters=a["counters"])
        count = 4 if a["rows"] == 64 else 2
        assert a["counters"][:3] == [0, 4, 4] and b["counters"][:3] == [0, count, count]
        assert b["counters"][3] - a["counters"][3] == (4 if count == 4 else 1)
        print(a["rows"], a["counters"], "->", b["counters"])
    edge = data["boundary"]
    assert (edge["rows"], edge["blocks"]) == (3073, 25)
    saved = load(arch, "replay")["boundary"][-1]
    assert edge["rows"] == saved["rows"] and edge["result_sha256"] == saved["result_sha256"]
    assert edge["counters"]["active"][3] - edge["counters"]["prefix"][3] == 2 * 50 - 3
    for name, count in (("prefix", 100), ("active", 98)):
        assert edge["counters"][name][:3] == [0, count, count + 48]
        diagnostic(name, data["diagnostic"][name])
    print(edge)
    accepted = decision(arch, job, data, "active")
    gate, total, _ = zip(*(row for pair in data["pairs"] for row in pair["prefix"]))
    print("baseline gate share of total CPU", f"{sum(gate)/sum(total):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain guarded body" if all(decisions.values()) else "keep live body")

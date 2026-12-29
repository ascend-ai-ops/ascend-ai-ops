"""Check which archived A2 body ran and recompute the per-request decision."""
import json

from active import diagnostic
from check import ARCHES, BASE, load, sha
from decode import split_gate
from lookup import decision


def review(arch, index):
    data, prior = load(arch, "route"), load(arch, "decode")
    for record, name in ((data, "route.json"), (prior, "decode.json")):
        entry = index[record["run"]]
        assert record["arch"] == arch and record["commit"] == entry["commit"]
        assert entry["jobs"][arch]["files"][name] == sha(BASE / arch / name)
    job = index[data["run"]]["jobs"][arch]
    route = data["route"]
    assert route["baseline"] == "decode" and route["archive_run"] == prior["run"]
    assert route["source_sha256"] == sha(BASE.parent / "ascendc/route.cc")
    assert route["decode_sha256"] == prior["decode"]["sha256"] == sha(BASE / arch / "decode.cc")
    assert data["live_sha256"] == sha(BASE.parent / "bridge" / arch / "live.cc")
    assert data["grid_sha256"] == sha(BASE.parent / "bridge/vllm-gridprep.patch")
    assert data["prefix_sha256"] == sha(BASE.parent / "triton-prefix.patch")
    for key in ("torch", "backend", "tilelang", "target", "clocks", "live_sha256", "grid_sha256", "prefix_sha256"):
        assert data[key] == prior[key]
    assert not data["device"] and not data["device_compile"] and data["simulated_streams"]
    base = data["prefix"]
    assert base["cache_entries"] == 1 and base["profile"] == prior["prefix"]["profile"]
    assert len(base["checks"]) == 4 and data["independent_outputs"] == 16
    assert [c["input_sha256"] for c in base["checks"]] == [c["input_sha256"] for c in prior["prefix"]["checks"]]
    assert data["result_sha256"] == [c["result_sha256"] for c in base["checks"]]
    # The previous x86 runner was a Xeon. Compare the new EPYC with an
    # archived run on the same model, never with the other CPU's timings.
    ref = load(arch, "hotquery")
    host = index[ref["run"]]["jobs"][arch]
    assert job["cpu"] == host["cpu"]
    assert host["files"]["hotquery.json"] == sha(BASE / arch / "hotquery.json")
    assert base["checks"] == ref["prefix"]["checks"]
    if job["cpu"] == index[prior["run"]]["jobs"][arch]["cpu"]:
        assert base["checks"] == prior["prefix"]["checks"]
    print(arch, "same-model match", ref["run"], "vs previous run",
          [a == b for a, b in zip(data["result_sha256"], prior["result_sha256"])])
    assert base["launches"] == prior["decode_launches"]
    assert [c["rows"] for c in base["launches"]] == [64, 1, 17, 1]
    assert len(data["route_launches"]) == len(prior["prefix"]["launches"]) == 4
    for a, b, live in zip(base["launches"], data["route_launches"], prior["prefix"]["launches"]):
        assert a == dict(live, counters=a["counters"]) and a["counters"] != live["counters"]
        assert b == (a if a["rows"] == 1 else live)
        print(a["rows"], a["counters"], "->", b["counters"])
    edge, old = data["boundary"], prior["boundary"]
    assert (edge["rows"], edge["blocks"]) == (3073, 25)
    assert edge["result_sha256"] == old["result_sha256"]
    assert edge["counters"] == {"prefix": old["counters"]["decode"], "route": old["counters"]["prefix"]}
    print("cold build/load ms", {k: v/1e6 for k, v in route.items() if k.endswith("_ns")})
    for name in ("prefix", "route"):
        sample = data["diagnostic"][name]
        diagnostic(name, sample)
        ns = sample["replay_ns"]
        replay = [a + b for a, b in zip(ns[:4], ns[4:])]
        print(name, "64, 1, 17, 1 replay us/call", [n / 2000 for n in replay])
        rest = [row[0] - n for row, n in zip(sample["rows"], replay)]
        for offset, phase in enumerate(("prefill", "decode")):
            print(phase, "gate outside replay us/request", sum(rest[offset::2]) / 4000)
    accepted = decision(arch, job, data, "route")
    split_gate(data["pairs"], "route")
    for name in ("prefix", "route"):
        gate, total, _ = zip(*(row for pair in data["pairs"] for row in pair[name]))
        print(name, "gate share of total CPU", f"{sum(gate)/sum(total):.3%}")
    return accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    index = json.loads((BASE / "index.json").read_text())
    decisions = {arch: review(arch, index) for arch in ARCHES}
    print(decisions, "retain route" if all(decisions.values()) else "keep decode")

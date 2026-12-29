"""Change only the synchronous A2 replay behind one warm BF16 launch plan."""
import ctypes as ct
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns, thread_time_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bridge"))
from join import HERE, Target, main, prepared
from jitpath import GRID, sha
from lookup import window
from replay import build, data, digest, gate_reference


def routed_paths(root, live):
    # Keep the exact same decode shared object on both sides of the pair.
    archive = HERE.parent / "evidence" / platform.machine()
    prior = json.loads((archive / "decode.json").read_text())
    item = prior["decode"]
    original = json.loads((archive / "ascendc.json").read_text())["live"]
    assert prior["live_sha256"] == original["sha256"]
    assert item["launch"] == original["launch"] and item["capacity"] == original["capacity"]
    source = Path(__file__).with_name("route.cc")
    start = perf_counter_ns()
    decode = build(archive, root, "decode", item)
    built = perf_counter_ns()
    lib = root / "route.so"
    subprocess.run(["g++", "-std=c++20", "-O2", "-fPIC", "-shared", source, "-o", lib], check=True)
    module = ct.CDLL(str(lib))
    module.bind_replays.argtypes = [ct.c_void_p, ct.c_void_p]
    module.bind_replays.restype = ct.c_bool
    if not module.bind_replays(live, decode):
        raise RuntimeError("could not bind the two replay entries")
    route = module.route
    route.argtypes, route.restype = decode.argtypes, decode.restype
    route.blocks = live.blocks  # identical emitted grid expressions, checked above
    meta = dict(baseline="decode", archive_run=prior["run"], decode_sha256=item["sha256"],
                source_sha256=sha(source), decode_build_load_ns=built - start,
                route_build_bind_ns=perf_counter_ns() - built)
    return {"prefix": decode, "route": route}, meta, prior


def boundary(paths):
    # 97 chunks, 49 active tasks. The final block has one idle task,
    # while the first 48 tasks must each hand off to a second chunk.
    n = 3073
    args = data(n, False)
    ref = gate_reference(args)
    hashes, counts = set(), {}
    for name, call in paths.items():
        g = torch.empty((n, 32))
        beta = torch.empty((n, 32), dtype=torch.bfloat16)
        counters = (ct.c_uint64 * 4)()
        assert call.blocks(n) == 25
        assert call(*(t.data_ptr() for t in (*args, g, beta)), n, counters) == 0
        torch.testing.assert_close(g.double(), ref[0], rtol=3e-6, atol=3e-6)
        assert torch.equal(beta, ref[1])
        hashes.add(digest(g, beta))
        counts[name] = list(counters)
        # A one-row tail of a large request must not take the decode branch.
        assert counters[0] == 0
        assert counters[1] == (98 if name == "active" else 100)
        assert counters[2] - counters[1] == 48
    assert len(hashes) == 1
    return dict(rows=n, blocks=25, counters=counts, result_sha256=hashes.pop())


def compare_replays(stub, io, run, cases, paths, prior=None):
    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    expected = [c["result_sha256"] for c in run.info["checks"]]

    def check(outputs):
        assert [digest(*out) for out in outputs] == expected

    # Retain Target.run's assertions for the new body as well. The reference
    # and the archived body were validated by prepared() on this same plan.
    variant, = paths.keys() - {"prefix"}
    stub.replay = paths[variant]
    _, outputs = window(run.invoke, cases, initial, 1)
    check(outputs)
    del outputs
    launches = stub.launches
    assert len(launches) == 4
    for i, (before, after) in enumerate(zip(run.info["launches"], launches, strict=True)):
        assert before == dict(after, counters=before["counters"])
        if variant == "route":
            # The archived bodies have distinct barrier counts on each
            # prefill. A single-row launch must use decode on both paths.
            original = prior["prefix"]["launches"][i]
            assert before == prior["decode_launches"][i]
            assert before["counters"] != original["counters"]
            assert after == (before if after["rows"] == 1 else original)
            continue
        assert before["counters"][:3] == [0, 4, 4]
        if variant == "decode":
            # Two on-chip row copies initialize the padded FP32 vector.
            assert after["counters"][0] == (2 if after["rows"] == 1 else 0)
            assert after["counters"][1] == 4
        else:
            calls = 4 if after["rows"] == 64 else 2
            assert after["counters"][:3] == [0, calls, calls]

    counters = (ct.c_uint64 * 4)()
    diagnostic = {}

    def traced(x, y, z, stream, function, packed, metadata, enter, leave, *values):
        args = io.unpack(*values)
        start = thread_time_ns()
        status = stub.replay(*args[2:6], *args[:2], args[8], counters)
        samples.append(thread_time_ns() - start)
        if status:
            raise RuntimeError("A2 CPU replay failed")

    def launch(x, y, z, stream, function, packed, metadata, enter, leave, *values):
        args = io.unpack(*values)
        if stub.replay(*args[2:6], *args[:2], args[8], counters):
            raise RuntimeError("A2 CPU replay failed")

    stub.run = traced
    for name, call in paths.items():
        stub.replay = call
        samples = []
        rows, outputs = window(run.invoke, cases, initial, 2)
        check(outputs)
        del outputs
        assert len(samples) == 8 and min(samples) > 0
        diagnostic[name] = dict(rows=rows, replay_ns=samples)

    # Switch the body outside each window. Keep JIT, allocator, stream
    # forwarding, native packet conversion and FP64 consumption identical.
    stub.run = launch
    assert sys.getprofile() is None and sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
    for call in paths.values():
        stub.replay = call
        window(run.invoke, cases, initial, 1)
    pairs, final = [], {}
    cycles = 4
    for i in range(12):
        order = list(paths) if i % 2 == 0 else list(reversed(paths))
        sample = dict(order=order)
        for name in order:
            stub.replay = paths[name]
            sample[name], outputs = window(run.invoke, cases, initial, cycles)
            if i == 11:
                final[name] = outputs
            del outputs
        pairs.append(sample)
    for outputs in final.values():
        check(outputs)
    inputs = {t.untyped_storage().data_ptr() for args in cases for t in args}
    storage = {t.untyped_storage().data_ptr() for outputs in final.values() for out in outputs for t in out[:2]}
    assert len(storage) == 16 and storage.isdisjoint(inputs)
    return dict(prefix=run.info, diagnostic=diagnostic, cycles=cycles, pairs=pairs,
                columns=["gate_ns", "total_ns", "wall_ns"], result_sha256=expected, independent_outputs=len(storage),
                **{variant + "_launches": launches})


def compare(work, path, native, io, replay, cases):
    subprocess.run(["git", "apply", GRID], cwd=work / "vllm", check=True)
    folder = Path(sys.argv[2]).resolve().parent
    variant = sys.argv[3] if len(sys.argv) > 3 else "active"
    assert variant in ("active", "decode", "route")
    prior = None
    with tempfile.TemporaryDirectory() as tmp:
        if variant == "route":
            paths, item, prior = routed_paths(Path(tmp), replay)
        else:
            item = json.loads((folder / (variant + "-source.json")).read_text())
            paths = {"prefix": replay, variant: build(folder, Path(tmp), variant, item)}
        stub = Target(io.unpack, paths["prefix"])
        edge = boundary(paths)
        if variant == "route":
            saved = prior["boundary"]["counters"]
            assert edge["counters"] == {"prefix": saved["decode"], "route": saved["prefix"]}
        with prepared(work, path, native, stub, cases, True) as run:
            result = compare_replays(stub, io, run, cases, paths, prior)
            result[variant] = item
            result.update(boundary=edge, grid_sha256=sha(GRID),
                          prefix_sha256=sha(HERE.parent / "triton-prefix.patch"))
            return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), compare)

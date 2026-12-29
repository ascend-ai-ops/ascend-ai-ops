# SPDX-License-Identifier: Apache-2.0
"""Compare warmed mixed-row vLLM BF16 handlers in isolated, pinned processes."""

import ast
from contextlib import ExitStack
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ARCH = platform.machine()
VARIANTS = ("original", "candidate")
SIZES = [64] + [1] * 15 + [64]
SHAPES = ("2560x18432", "9216x2560")
PREFILL, DECODE = "BA4b4a", "BA16a32b2a"
STAGES = {"prefill": (0, 1), "first_decode": (1, 2), "steady_decode": (2, 16),
          "return_prefill": (16, 17), "total": (0, 17)}
CLOCKS = ("thread_ns", "wall_ns")


def write(path, **data):
    path.write_text(json.dumps(dict(arch=ARCH, **data), indent=2, allow_nan=False) + "\n")


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def physical(ptr, length):
    # The handler owns this memory. Consume the view before any further execute().
    return hashlib.sha256((ctypes.c_ubyte * length).from_address(ptr)).hexdigest()


def packed_digest(weight, tag):
    # Logical oneDNN [a=K,b=N] lives in the input as [N,K].
    n, k = weight.shape
    if tag == PREFILL:
        view = weight.view(n // 4, 4, k // 4, 4).permute(0, 2, 1, 3)
    else:
        assert tag == DECODE
        view = weight.view(n // 32, 32, k // 32, 16, 2).permute(0, 2, 3, 1, 4)
    packed = view.contiguous()
    return physical(packed.data_ptr(), packed.nbytes)


def snapshot(handlers, weights):
    result = []
    for handler, weight in zip(handlers, weights):
        ptr, desc = handler.layout()
        n = desc["bytes"]
        # Do not read beyond the expected allocation on unsupported layouts.
        desc["sha256"] = physical(ptr, n) if n == weight.nbytes else None
        result.append(desc)
    return result


def worker(root, out, variant, mode):
    sys.path.insert(0, str(HERE.parent / "probe"))
    import sequence as seq
    import fixture
    import torch

    assert len(os.sched_getaffinity(0)) == 1 and variant in VARIANTS
    assert (os.environ.get("ONEDNN_VERBOSE") == "1") == (mode == "trace")
    torch.set_num_threads(1)
    # Use the build's pinned vLLM checkout with the same checks as the probe.
    def source(path):
        data = (root / "vllm" / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == fixture.DIGESTS[path], path
        return ast.parse(data)

    with patch.object(fixture, "source", source), patch.object(seq.hot, "source", source):
        forward = seq.hot.forward()
        activate = seq.hot.eager_activation()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "libprepack.so").symlink_to(root / f"lib{variant}.so")
        lib = seq.hot.api(Path(tmp))
    lib.prepack_rows.restype = ctypes.c_int
    lib.prepack_rows.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    weights = seq.projections()[1], seq.down_weight()
    inputs = [seq.samples((m, 2560), 190 + i, 31, 64) for i, m in enumerate(SIZES)]

    def marker(step):
        if mode == "trace":
            print("EVENT mixed", step, flush=True)

    def activation(x):
        nonlocal act
        act = activate(x)
        return act

    def steps(outputs):
        rows = []
        for m, (g, a, y) in zip(SIZES, outputs, strict=True):
            for value, width in zip((g, a, y), (18432, 9216, 2560)):
                assert value.shape == (m, width) and value.dtype == torch.bfloat16 and value.isfinite().all()
            rows.append(dict(m=m, gate=seq.digest(g), activation=seq.digest(a), down=seq.digest(y)))
        return rows

    act = None
    with torch.no_grad(), ExitStack() as stack:
        marker("create")
        gate, down = handlers = tuple(seq.Projection(lib, w, stack) for w in weights)
        layer = SimpleNamespace(gate_up_proj=lambda x: (gate(x), None), act_fn=activation,
                                down_proj=lambda x: (down(x), None), expert_gate=None)
        if mode != "timed":
            storage, outputs = {}, []
            if mode == "verify":
                storage["create"] = snapshot(handlers, weights)
            for i, x in enumerate(inputs):
                marker(i)
                y = forward(layer, x)
                assert y is down.output
                outputs.append((gate.output, act, y))
                if mode == "verify" and i in (0, 1, 15, 16):
                    storage[str(i)] = snapshot(handlers, weights)
            marker("end")
            if mode == "verify":
                refs = {tag: [packed_digest(w, tag) for w in weights] for tag in (PREFILL, DECODE)}
                assert all(a != b for a, b in zip(refs[PREFILL], refs[DECODE]))
                write(out / f"{variant}.json", variant=variant, steps=steps(outputs), storage=storage,
                      references=refs, weights=[seq.digest(w) for w in weights], inputs=[seq.digest(t) for t in inputs])
            return

        # Keep these two handlers across warmup and every measured request.
        gc.disable()
        for command in sys.stdin:
            assert command.strip() == "round"
            outputs = []
            marks = [seq.point()]
            for x in inputs:
                y = forward(layer, x)
                outputs.append((gate.output, act, y))
                marks.append(seq.point())
            elapsed = {key: {name: marks[b][j] - marks[a][j] for name, (a, b) in STAGES.items()}
                       for j, key in enumerate(CLOCKS)}
            # Hash every intermediate outside the entire round's timing window.
            print(json.dumps(dict(arch=ARCH, elapsed=elapsed, outputs=fingerprint(steps(outputs)))), flush=True)


def inspect(path):
    events = {}
    lines = []
    current = None
    for line in path.read_text().splitlines():
        if line.startswith("EVENT mixed "):
            lines.append(line)
            key = line.split()[-1]
            if key == "end":
                current = None
            else:
                assert key not in events
                current = events[key] = dict(reorders=[], matmuls=[])
        elif current is not None and "primitive,exec,cpu," in line:
            lines.append(line)
            op = line.split("primitive,exec,cpu,", 1)[1].rsplit(",", 1)[0]
            if op.startswith("matmul,"):
                current["matmuls"].append(op)
            elif op.startswith("reorder,"):
                current["reorders"].append(op)
    assert list(events) == ["create", *map(str, range(len(SIZES)))]
    path.write_text("\n".join(lines) + "\n")
    return events


def matches_reorders(events, variant):
    expected = {"create": ("ba", PREFILL)}
    if variant == "original":
        expected.update({"1": (PREFILL, DECODE), "16": (DECODE, PREFILL)})
    for step, entry in events.items():
        ops = entry["reorders"]
        if step not in expected:
            if ops:
                return False
            continue
        src, dst = expected[step]
        if len(ops) != 2 or any(f"src:bf16::blocked:{src}::f0 dst:bf16::blocked:{dst}::f0" not in op
                                or not op.endswith("," + shape) for op, shape in zip(ops, SHAPES)):
            return False
    return True


def matches_matmuls(events):
    if events["create"]["matmuls"]:
        return False
    for i, m in enumerate(SIZES):
        ops = events[str(i)]["matmuls"]
        tag = PREFILL if m == 64 else DECODE
        if len(ops) != 2:
            return False
        for op, shape in zip(ops, SHAPES):
            if ("wei:bf16:" not in op or f":blocked:{tag}::f0" not in op
                    or not op.endswith(f",{m}x{shape.split('x')[0]}:{shape}")):
                return False
    return True


def matches_storage(record):
    tags = {"create": PREFILL, "0": PREFILL, "1": DECODE, "15": DECODE, "16": PREFILL}
    for step, tag in tags.items():
        layouts = record["storage"][step]
        if [w["bytes"] for w in layouts] != [18432 * 2560 * 2, 2560 * 9216 * 2]:
            return False
        if any(w["original_order"] for w in layouts):
            return False
        if [w["sha256"] for w in layouts] != record["references"][tag]:
            return False
    return True


def summarize(pairs):
    result = {}
    for clock in CLOCKS:
        result[clock] = {}
        for part in STAGES:
            old, new = [[row[v][clock][part] for row in pairs] for v in VARIANTS]
            savings = [a - b for a, b in zip(old, new)]
            result[clock][part] = dict(original=median(old), candidate=median(new),
                                       paired_saved=median(savings), faster_pairs=sum(d > 0 for d in savings),
                                       paired_pct=median(d * 100 / a for d, a in zip(savings, old)))
    return result


def measure(cmd, out, expected):
    with ExitStack() as stack:
        tasks = {v: stack.enter_context(subprocess.Popen(cmd(v, "timed"), text=True,
                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)) for v in VARIANTS}
        records = {v: [] for v in VARIANTS}

        def request(v):
            p = tasks[v]
            print("round", file=p.stdin, flush=True)
            row = json.loads(p.stdout.readline())
            assert row["arch"] == ARCH and row["outputs"] == expected
            records[v].append(row)
            return row["elapsed"]

        for v in VARIANTS:
            request(v)
        pairs = [{v: request(v) for v in (VARIANTS if i % 2 == 0 else VARIANTS[::-1])} for i in range(9)]
        for v, p in tasks.items():
            p.stdin.close()
            assert p.wait(timeout=60) == 0
            write(out / f"{v}-timed.json", variant=v, warmup=records[v][0], rounds=records[v][1:])
    return dict(pairs=pairs, summary=summarize(pairs))


def main(root, out):
    assert ARCH == "aarch64" and not os.environ.get("ONEDNN_VERBOSE") and not os.environ.get("DNNL_VERBOSE")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    os.environ.update(OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1")
    out.mkdir(parents=True, exist_ok=True)
    pair = json.loads((root / "pair.json").read_text())
    assert pair["arch"] == ARCH

    def cmd(variant, mode):
        return [sys.executable, "-u", Path(__file__).resolve(), root, out, variant, mode]

    traces, results = {}, {}
    for v in VARIANTS:
        lib = root / f"lib{v}.so"
        with lib.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == pair["sha256"][lib.name]
        log = out / f"{v}.txt"
        with log.open("w") as stream:
            subprocess.run(cmd(v, "trace"), check=True, env=dict(os.environ, ONEDNN_VERBOSE="1"), stdout=stream)
        traces[v] = inspect(log)
        subprocess.run(cmd(v, "verify"), check=True)
        results[v] = json.loads((out / f"{v}.json").read_text())
    base, new = [results[v] for v in VARIANTS]
    checks = dict(inputs_match=all(base[k] == new[k] for k in ("weights", "references", "inputs")),
                  outputs_match=base["steps"] == new["steps"], storage_match=base["storage"] == new["storage"],
                  storage_reference=all(matches_storage(r) for r in results.values()),
                  target_matmuls=all(matches_matmuls(t) for t in traces.values()),
                  matmuls_match=all(traces["original"][k]["matmuls"] == traces["candidate"][k]["matmuls"]
                                    for k in traces["original"]),
                  original_reorders=matches_reorders(traces["original"], "original"),
                  candidate_reorders=matches_reorders(traces["candidate"], "candidate"))
    reorders = {v: {k: len(event["reorders"]) for k, event in t.items()} for v, t in traces.items()}
    hit = all(checks[k] for k in ("target_matmuls", "matmuls_match", "original_reorders", "candidate_reorders"))
    status = "unmatched" if not hit else ("verified" if all(checks.values()) else "mismatch")
    print(status, checks, reorders, flush=True)
    timing = measure(cmd, out, fingerprint(base["steps"])) if status == "verified" else None
    write(out / "mixed.json", cpu=cpu, sizes=SIZES, checks=checks, status=status, reorders=reorders, timing=timing)
    if timing:
        print(timing["summary"], flush=True)
    assert status != "mismatch"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("mixed verification requires assertions")
    root, out = (Path(s).resolve() for s in sys.argv[1:3])
    if len(sys.argv) == 3:
        main(root, out)
    else:
        worker(root, out, *sys.argv[3:])

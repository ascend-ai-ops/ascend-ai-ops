"""Verify full MLP outputs, actual descriptor changes and paired constructor+first cost."""
from contextlib import ExitStack
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
VARIANTS = ("original", "candidate")
SIZES = [18432 * 2560 * 2, 2560 * 9216 * 2]


def inspect(path, expected):
    events = {}
    active = None
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("EVENT "):
            _, sequence, step = line.split()
            active = None if step == "end" else f"{sequence}-{step}"
            if active:
                assert active not in events
                events[active] = dict(reorders=0, matmuls=[])
            lines.append(line)
        elif active and "primitive,exec,cpu," in line:
            lines.append(line)
            rec = events[active]
            if ",reorder," in line:
                rec["reorders"] += 1
            if ",matmul," in line:
                rec["matmuls"].append(line.split("primitive,exec,cpu,", 1)[1].rsplit(",", 1)[0])
    for order in ("decode", "mixed"):
        assert not events[order+"-create"]["matmuls"]
        for i, row in enumerate(expected[order]["steps"]):
            mm = events[f"{order}-{i}"]["matmuls"]
            m = row["m"]
            assert len(mm) == 2 and f"{m}x2560:2560x18432" in mm[0] and f"{m}x9216:9216x2560" in mm[1]
    return events, "\n".join(lines) + "\n"


def summarize(pairs):
    summary = {}
    for clock in ("thread_ns", "wall_ns"):
        summary[clock] = {}
        for part in ("create", "first", "total"):
            base, new = [[item[name][clock][part] for item in pairs] for name in VARIANTS]
            delta = [a - b for a, b in zip(base, new)]
            summary[clock][part] = dict(original=median(base), candidate=median(new),
                paired_saved=median(delta), faster_pairs=sum(x > 0 for x in delta),
                paired_pct=median(100 * d / a for d, a in zip(delta, base)))
    return summary


def measure(cmd, expected):
    with ExitStack() as stack:
        tasks = {v: stack.enter_context(subprocess.Popen(cmd(v, "timed"), text=True,
                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)) for v in VARIANTS}

        def first(name):
            p = tasks[name]
            print("first", file=p.stdin, flush=True)
            result = json.loads(p.stdout.readline())
            assert result["observed"] == expected
            return result["elapsed"]

        for name in VARIANTS:
            first(name)
        pairs = [{v: first(v) for v in VARIANTS[::1 if i % 2 == 0 else -1]} for i in range(9)]
        for p in tasks.values():
            p.stdin.close()
            assert p.wait(timeout=60) == 0
    return dict(pairs=pairs, summary=summarize(pairs))


def run(root, out):
    assert __debug__ and platform.machine() == "aarch64" and not os.environ.get("ONEDNN_VERBOSE")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    def cmd(v, mode):
        return [sys.executable, "-u", HERE / "sequence.py", root, v, mode, out]

    pair = json.loads((root / "pair.json").read_text())
    traces, results = {}, {}
    for v in VARIANTS:
        lib = root / f"lib{v}.so"
        with lib.open("rb") as f:
            assert file_digest(f, "sha256").hexdigest() == pair["sha256"][lib.name]
        log = root / f"{v}.txt"
        with log.open("w") as stream:
            subprocess.run(cmd(v, "trace"), check=True, env=dict(os.environ, ONEDNN_VERBOSE="1"), stdout=stream)
        results[v] = json.loads((out / f"{v}.json").read_text())
        traces[v], text = inspect(log, results[v])
        (out / f"{v}.txt").write_text(text)
    base, new = [results[v] for v in VARIANTS]
    assert base["weights"] == new["weights"]
    keys = ("m", "gate", "activation", "down")
    def values(row):
        return {k: row[k] for k in keys}
    report = dict(arch=platform.machine(), cpu=cpu, timing=None)
    for order, n in (("decode", 16), ("mixed", 17)):
        same = sizes = primitive = True
        changes = {}
        for v in VARIANTS:
            r = results[v][order]
            assert len(r["steps"]) == n
            sizes &= all([w["bytes"] for w in item] == SIZES for item in
                         [r["initial"]] + [s["weights"] for s in r["steps"]])
            changes[v] = [traces[v][f"{order}-{i}"]["reorders"] for i in ["create", *range(n)]]
        for i in range(n):
            same &= values(base[order]["steps"][i]) == values(new[order]["steps"][i])
            primitive &= (traces["original"][f"{order}-{i}"]["matmuls"] ==
                          traces["candidate"][f"{order}-{i}"]["matmuls"])
        report[order] = dict(outputs_match=same, matmuls_match=primitive, expected_bytes=sizes,
                             reorders=changes, totals={v: sum(t) for v, t in changes.items()})
    print(report, flush=True)
    ok = all(report[k][check] for k in ("decode", "mixed")
             for check in ("outputs_match", "matmuls_match", "expected_bytes"))
    counts = report["decode"]["reorders"]
    removed = counts["original"] == [2, 2] + [0]*15 and counts["candidate"] == [2] + [0]*16
    unchanged = not any(new["decode"]["steps"][0]["storage_changed"])
    report["first_reorder_bytes_removed"] = sum(SIZES) if removed and unchanged else None
    if ok and removed and unchanged:
        report["timing"] = measure(cmd, values(base["decode"]["steps"][0]))
        print(report["timing"]["summary"], flush=True)
    (out / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert ok


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

"""Run both UPDATE launchers on the shared-page request and time only C++ submission."""
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("stable_update_replay", HERE.parent / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

sha = replay.shared.sha
UPDATED = "7f75a1de43095ec3b0579d549fa42911423374f8e75b4bc89f86d32a2f3f18de"
FIELDS = ("output_new", "output_delete", "workspace_new", "workspace_delete",
          "supplied_delete", "unexpected")
HANDLES = ct.POINTER(ct.c_void_p)
WORDS = ct.POINTER(ct.c_uint64)


def build(root, candidate):
    src = root / replay.PREFIX
    common = src / "src/stable_causal_conv1d_common.cpp"
    for delta, expected in [(HERE.parent / "reuse.patch", replay.PIN["updated"]),
                            (HERE / "owner.patch", UPDATED)][:1 + int(candidate)]:
        subprocess.run(["git", "apply", "--whitespace=error", delta], cwd=root, check=True)
        assert sha(common) == expected

    def compile_so(name, wraps=()):
        target = root / (name + ".so")
        lib = Path(replay.torch.__file__).parent / "lib"
        subprocess.run(["g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-fvisibility=hidden",
                        "-fno-gnu-unique", "-DFLA_STABLE_NO_DEBUG_PROBE", "-I", src,
                        "-I", src / "include", "-I", src / "include/torch_stable_abi",
                        HERE / (name + ".cc"), "-L", lib, "-Wl,--no-as-needed",
                        *["-Wl,--wrap=aoti_torch_" + w for w in wraps],
                        "-Wl,-z,defs", "-ltorch_cpu", "-lc10", "-ltorch", "-ldl", "-o", target],
                       check=True)
        return ct.CDLL(str(target))

    probe = compile_so("probe", ["get_dim", "new_uninitialized_tensor", "delete_tensor_object"]).owner_update
    probe.argtypes, probe.restype = [HANDLES, HANDLES, ct.c_void_p, WORDS, WORDS, WORDS], ct.c_int
    timer = compile_so("timer").owner_clock
    timer.argtypes, timer.restype = [HANDLES, ct.c_size_t], ct.c_int64
    return probe, timer


def paired(timers, handles):
    batch = 1024
    pairs = []
    for i in range(14):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        ns = {k: timers[k](handles, batch) for k in order}
        assert min(ns.values()) > 0, ns
        if i >= 2:
            pairs.append([ns[0], ns[1]])
    delta = [(a - b) / batch for a, b in pairs]
    result = dict(clock="CLOCK_THREAD_CPUTIME_ID", calls_per_batch=batch, warmup_pairs=2,
                  order="alternating AB/BA, columns always reuse/owner", batch_ns=pairs,
                  median_ns_each=[statistics.median(column) / batch for column in zip(*pairs)],
                  median_paired_ns_saved=statistics.median(delta),
                  faster_pairs=sum(v > 0 for v in delta),
                  scope="unwrapped C++ UPDATE through mock enqueue, fresh handles made before clock")
    print("launcher CPU", result, flush=True)
    return result


def main(root, folder):
    bind_abi = replay.bind
    timers, timing, records = [], {}, [[], []]

    def compile_abi(tree, candidate):
        probe, timer = build(tree, candidate)
        timers.append(timer)
        return probe

    def bind(probe, candidate, checks):
        def observed(handles, addresses, ring, counts, report):
            events = (ct.c_uint64 * len(FIELDS))()
            try:
                # Borrow only the first live decode for both timers. The probe
                # below takes and releases the original six references once.
                if not timing:
                    timing.update(paired(timers, handles))
            finally:
                rc = probe(handles, addresses, ring, counts, report, events)
            shell = int(not candidate)
            assert list(events) == [shell, shell, 1, 1, 6, 0], list(events)
            records[candidate].append(dict(zip(FIELDS, events, strict=True)))
            return rc

        # Both variants already reuse metadata, including the control.
        return bind_abi(observed, True, checks)

    with patch.object(replay, "compile_abi", compile_abi), patch.object(replay, "bind", bind):
        replay.main(root, folder)
    raw = folder / "abi.json"
    result = json.loads(raw.read_text())
    prior = HERE.parent / "evidence" / result["arch"] / "abi.json"
    baseline = json.loads(prior.read_text())
    assert result["stable"]["updated"] == baseline["stable"]["updated"]
    for label, events in zip(("original", "candidate"), records, strict=True):
        side = result["variants"][label]
        assert len(events) == 15 and len(side["request"]["steps"]) == 16
        assert side["abi"] == baseline["variants"]["candidate"]["abi"]
        assert side["per_decode"] == baseline["variants"][label]["per_decode"]
        side["abi"].update(handles_per_decode=events[0],
                           handles_total={k: sum(row[k] for row in events) for k in FIELDS})
        print(label, side["abi"], flush=True)
    result["stable"].update(reuse_sha256=replay.PIN["updated"], updated=UPDATED,
                            owner_patch=sha(HERE / "owner.patch"), prior_manifest=sha(prior))
    result["launcher"] = timing
    (folder / "owner.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    raw.unlink()


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[2]))

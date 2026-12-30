# SPDX-License-Identifier: Apache-2.0
"""Gate a paired Arm timing window on actual oneDNN transitions and output bytes."""
import ast
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, redirect_stdout
from enum import Enum
import importlib.util
import logging
from types import SimpleNamespace as NS
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
LAYERS = HERE.parents[1] / "retain/layers"
LABELS = ("original", "candidate")
ARM = platform.machine() == "aarch64"
STEPS = ("prefill", "decode", "return_prefill")
P, D = "BA4b4a", "BA16a32b2a"


def emit(message):
    print(json.dumps(message), flush=True)


def worker(root, out, label):
    sys.path.insert(0, str(LAYERS))
    import verify as check
    from verify import torch, fixture

    with redirect_stdout(sys.stderr), torch.no_grad():
        lib = root / f"ops-{label}.so"
        with lib.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == json.loads(
                (out / "ops.json").read_text())[label]
        torch.ops.load_library(str(lib))
        layers = check.caller.load(root / "vllm")
        prefill = fixture.samples((64, 2560), 30, 31, 64)
        inputs = (prefill, prefill[:1], prefill)
        assert torch.get_num_threads() == 3 and len(layers) == 2
        gc.collect()
        gc.disable()
    with torch.no_grad():
        for line in sys.stdin:
            assert line.strip() == "round"
            output = [None] * 3
            stamps = [0] * 4
            stamps[0] = perf_counter_ns()
            for i, x in enumerate(inputs):
                output[i] = layers[1](layers[0](x))
                stamps[i + 1] = perf_counter_ns()
            ns = {k: stamps[i+1] - stamps[i] for i, k in enumerate(STEPS)}
            ns["total"] = stamps[-1] - stamps[0]
            masks = {tuple(sorted(os.sched_getaffinity(int(t.name))))
                     for t in Path("/proc/self/task").iterdir()}
            emit(dict(wall_ns=ns, outputs=[fixture.digest(t) for t in output],
                      thread_masks=sorted(masks)))


def timing(root, out, expected, cpus):
    with ExitStack() as stack:
        procs = {v: stack.enter_context(subprocess.Popen(
            [sys.executable, "-u", __file__, root, out, v], text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)) for v in LABELS}

        def roundtrip(v):
            p = procs[v]
            print("round", file=p.stdin, flush=True)
            data = json.loads(p.stdout.readline())
            assert data["outputs"] == expected
            assert all([cpu] in data["thread_masks"] for cpu in cpus), data["thread_masks"]
            return data

        warm = {v: roundtrip(v) for v in LABELS}
        pairs = [{v: roundtrip(v)["wall_ns"] for v in (LABELS if i % 2 == 0 else LABELS[::-1])}
                 for i in range(8)]
        for p in procs.values():
            p.stdin.close()
            assert p.wait(timeout=90) == 0
    summary = {}
    for key in (*STEPS, "total"):
        a, b = ([p[v][key] for p in pairs] for v in LABELS)
        delta = [x-y for x, y in zip(a, b, strict=True)]
        summary[key] = dict(original=median(a), candidate=median(b), paired_saved=median(delta),
                            wins=sum(x > 0 for x in delta),
                            paired_pct=median(100*d/x for d, x in zip(delta, a, strict=True)))
    return dict(warmup=warm, pairs_ns=pairs, summary_ns=summary)


def observe(root, out, label):
    # verify.one checks the upstream pin, library, handler order and both handoffs.
    log = out / (label + ".txt")
    with log.open("w") as f:
        subprocess.run([sys.executable, "-u", LAYERS / "verify.py", root, out, label],
                       check=True, stdout=f, env=dict(os.environ, ONEDNN_VERBOSE="1"))
    ops = [line for line in log.read_text().splitlines() if "primitive,exec,cpu," in line
           and ("bf16" in line and ("cpu,matmul," in line or "cpu,reorder," in line))]
    log.write_text("\n".join(ops) + "\n")
    matmul, reorder = [], []
    for line in ops:
        op = line.split("primitive,exec,cpu,", 1)[1].rsplit(",", 1)[0]
        (matmul if op.startswith("matmul,") else reorder).append(op)
    events = json.loads((out / f"{label}.json").read_text())["events"]
    return events, matmul, reorder


def manager(root, out):
    # Load the pinned upstream class, substituting the single-node topology
    # provider and the TP1 configuration, not its selector or environment logic.
    path = root / "vllm/vllm/utils/ompmultiprocessing.py"
    cls, = [n for n in ast.parse(path.read_bytes()).body
            if isinstance(n, ast.ClassDef) and n.name == "OMPProcessManager"]
    available = sorted(os.sched_getaffinity(0))
    table = subprocess.check_output(["lscpu", "-p=CPU,CORE,NODE", "--online"], text=True)
    ids = [list(map(int, line.split(","))) for line in table.splitlines() if not line.startswith("#")]
    allowed = [NS(id=i, physical_core=c, numa_node=n) for i, c, n in ids if i in available]
    assert len(allowed) == 4 and {x.numa_node for x in allowed} == {0}
    topology = NS(get_visible_memory_node=lambda _: [0], get_allowed_cpu_list=lambda: allowed)
    arch = Enum("Arch", "ARM X86 S390X POWERPC RISCV")
    env = dict(os=os, Callable=Callable, contextmanager=contextmanager, LogicalCPUInfo=NS,
               current_platform=NS(is_cpu=lambda: True,
                                   get_cpu_architecture=lambda: arch.ARM if ARM else arch.X86),
               CpuArchEnum=arch, cr_utils=topology, logger=logging.getLogger("cpu"),
               envs=NS(VLLM_CPU_NUM_OF_RESERVED_CPU=None, VLLM_CPU_OMP_THREADS_BIND="auto"))
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), env)
    parallel = NS(local_world_size=1, data_parallel_rank_local=0, assigned_physical_gpu_ids=None,
                  _api_process_count=1)
    omp = json.loads((root / "pair.json").read_text())["openmp"]
    torch_dir = Path(importlib.util.find_spec("torch").origin).parent
    runtime = next((p for p in (torch_dir / "lib" / omp, torch_dir.parent / "torch.libs" / omp)
                    if p.is_file()), None)
    if runtime is None:
        runtime = Path(subprocess.check_output(["g++", "-print-file-name=libgomp.so"],
                                              text=True).strip()).resolve(strict=True)
    assert runtime.name == omp
    os.environ.update(LD_PRELOAD=str(runtime), OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    bind = env["OMPProcessManager"](NS(parallel_config=parallel, kv_transfer_config=None))
    cpus, = bind.cpu_lists
    assert bind.use_gomp and cpus and len(bind.reserved_cpu_list) == 1
    if ARM:
        assert len(cpus) == 3
    with bind.configure_omp_envs(0, 0):
        info = dict(available=available, cpus=cpus, reserved=bind.reserved_cpu_list,
                    topology=ids, threads=os.environ["OMP_NUM_THREADS"],
                    affinity=os.environ["GOMP_CPU_AFFINITY"], omp=omp,
                    manager_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (out / "binding.json").write_text(json.dumps(info, indent=2) + "\n")
        main(root, out, available, cpus)


def main(root, out, available, cpus):
    assert not os.environ.get("ONEDNN_VERBOSE") and not os.environ.get("DNNL_VERBOSE")
    (a, mm, old), (b, nn, new) = [observe(root, out, v) for v in LABELS]
    for x, y in zip(a, b, strict=True):
        assert all(x[k] == y[k] for k in x if k != "storage_id"), (x, y)
        assert x["threads"] == len(cpus) and x["omp"] and not x["held"]
    assert len(a) == 12
    tags = [("ba", P), (P, D), (D, P)]
    shapes = ("2560x18432", "9216x2560") * 2
    expected = [(src, dst, shape) for src, dst in tags for shape in shapes]
    checks = dict(layouts=all(x["layout"] == (P if x["m"] == 64 else D)
                              and x["packed"] for x in a),
                  same_primitives=mm == nn and len(mm) == 12,
                  exact_baseline=len(old) == 12 and all(
                      f"src:bf16::blocked:{src}::f0 dst:bf16::blocked:{dst}::f0" in op
                      and op.endswith("," + shape)
                      for op, (src, dst, shape) in zip(old, expected, strict=True)),
                  only_initial=len(new) == 4 and new == old[:4])
    status = "non_acl_control"
    measured = None
    if ARM:
        status = "unmatched"
        if all(checks.values()):
            assert [x["packed"] for x in a[:4]] == [x["packed"] for x in a[-4:]]
            assert all(a[i]["packed"] != a[i+4]["packed"] for i in range(4))
            measured = timing(root, out, [x["output"] for x in a[3::4]], cpus)
            status = "verified"
            print(measured["summary_ns"])
    result = dict(arch=platform.machine(), available=available, cpus=cpus, checks=checks,
                  equal_projections=len(a), status=status, reorders=[len(old), len(new)],
                  matmuls=[len(mm), len(nn)], timing=measured)
    print(status, checks, result["reorders"])
    (out / "team.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    assert __debug__
    root, out = [Path(p).resolve() for p in sys.argv[1:3]]
    if len(sys.argv) == 3:
        manager(root, out)
    else:
        worker(root, out, sys.argv[3])

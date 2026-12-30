# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""One paired wall-clock run of the two previously verified CPU requests."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
from statistics import median
import subprocess
import sys
from time import perf_counter_ns, sleep

import psutil

HERE = Path(__file__).resolve().parent
WORKER = HERE.parent
EVIDENCE = WORKER / "evidence/aarch64"
sys.path.insert(0, str(WORKER))
import request


class WorkerInfo:
    """One named RPC before warmup. No hooks, dispatch modes or operator logging."""

    def arm_timing_info(self):
        import torch
        import vllm
        from vllm import _cpu_ops

        package = Path(vllm.__file__).resolve().parent
        mapped = {Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/vllm/_C" in line and line.endswith(".so")}
        extension, = [p for p in mapped if p.parent == package and p.name.startswith(("_C.", "_C_SVE"))]
        with extension.open("rb") as f:
            fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
        model = self.get_model()
        assert self.parallel_config.tensor_parallel_size == 1 and len(model.model.layers) == 2
        return dict(pid=os.getpid(), arch=os.uname().machine, torch=str(torch.__version__),
                    acl=_cpu_ops.is_onednn_acl_supported(), runner=type(self.model_runner).__name__,
                    model=type(model).__name__, extension=extension.name, sha256=fingerprint,
                    threads=torch.get_num_threads(), omp=os.environ.get("OMP_NUM_THREADS"),
                    affinity=os.environ.get("GOMP_CPU_AFFINITY"))


def generate(llm, sampling_cls):
    first, second = ({"prompt_token_ids": ids.copy()} for ids in request.PROMPTS)
    two, one = (sampling_cls(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False)
                for n in (2, 1))
    start = perf_counter_ns()
    a = llm.generate(first, two, use_tqdm=False)
    mid = perf_counter_ns()
    b = llm.generate(second, one, use_tqdm=False)
    end = perf_counter_ns()
    ids = []
    for outputs, prompt in zip((a, b), request.PROMPTS, strict=True):
        output, = outputs
        completion, = output.outputs
        assert output.finished and output.prompt_token_ids == prompt
        ids.append(list(completion.token_ids))
    return dict(token_ids=ids, wall_ns=dict(prefill_decode=mid-start, return_prefill=end-mid,
                                           total=end-start))


def drive(root):
    # Keep the protocol pipe private. All output from vLLM and its children goes to stderr.
    reply = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    request.offline()
    request.prepare(root)
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(root), load_format="dummy", generation_config="vllm",
        skip_tokenizer_init=True, trust_remote_code=False, dtype="bfloat16",
        tensor_parallel_size=1, pipeline_parallel_size=1, enforce_eager=True,
        max_num_seqs=1, max_model_len=128, max_num_batched_tokens=128,
        kv_cache_memory_bytes=256 << 20, enable_prefix_caching=False,
        worker_extension_cls="paired.WorkerInfo", kernel_config={"enable_jit_warmup": False},
        seed=42, disable_log_stats=True,
    )
    try:
        worker, = llm.collective_rpc("arm_timing_info")
        print(json.dumps(worker), file=reply, flush=True)
        for line in sys.stdin:
            assert line == "run\n"
            print(json.dumps(generate(llm, SamplingParams)), file=reply, flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown()


def pause(proc, worker_pid):
    # The driver blocks on stdin, but a vLLM executor can still spin. Stop the
    # entire session's process group and verify the worker is part of it.
    os.killpg(proc.pid, signal.SIGSTOP)
    driver = psutil.Process(proc.pid)
    for _ in range(200):
        tree = [driver, *driver.children(recursive=True)]
        assert worker_pid in {p.pid for p in tree}
        assert all(os.getpgid(p.pid) == proc.pid for p in tree)
        if all(p.status() == psutil.STATUS_STOPPED for p in tree):
            return len(tree)
        sleep(0.005)
    raise RuntimeError("a background engine did not stop")


@contextmanager
def resident(source, model):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (source, HERE, WORKER))),
               PIP_NO_INDEX="1")
    proc = subprocess.Popen([sys.executable, "-u", __file__, model], cwd=source.parent, env=env,
                            start_new_session=True, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGCONT)
            proc.stdin.close()
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        proc.stdout.close()
        if proc.returncode and sys.exc_info()[0] is None:
            raise RuntimeError(f"driver exited with status {proc.returncode}")


def summary(pairs):
    result = {}
    for key in ("prefill_decode", "return_prefill", "total"):
        a = [p["original"]["wall_ns"][key] for p in pairs]
        b = [p["candidate"]["wall_ns"][key] for p in pairs]
        delta = [x-y for x, y in zip(a, b, strict=True)]
        result[key] = dict(original=median(a), candidate=median(b), paired_saved=median(delta),
                           paired_pct=median(100*d/x for d, x in zip(delta, a, strict=True)),
                           wins=sum(d > 0 for d in delta))
    return result


def main(cache, temp, out):
    import verify

    expected = json.loads((EVIDENCE / "worker.json").read_text())
    assert expected["vllm"] == request.REV and expected["status"] == "verified"
    assert expected["equal_projections"] == 12 and expected["equal_forwards"] == 3
    assert expected["reorders"] == [12, 4] and all(expected["checks"].values())
    tokens = [r["token_ids"] for r in expected["requests"]]
    assert tokens == [[95, 95], [191]]
    info = verify.authenticate(cache, out)
    assert (out / "build.json").read_bytes() == (EVIDENCE / "build.json").read_bytes()
    temp.mkdir(parents=True)
    original = verify.checkout(temp, "vllm-project/vllm")
    assert verify.digest(original / "csrc/cpu/dnnl_helper.cpp") == info["variants"]["original"]["source"]
    shutil.copyfile(original / "LICENSE", out / "LICENSE.vllm")
    if (original / "NOTICE").exists():
        shutil.copyfile(original / "NOTICE", out / "NOTICE.vllm")
    verify.run(sys.executable, "setup.py", "egg_info", cwd=original,
               env=dict(os.environ, VLLM_TARGET_DEVICE="cpu", PIP_NO_INDEX="1"))
    candidate = shutil.copytree(original, temp / "second/vllm", symlinks=True,
                                ignore=shutil.ignore_patterns(".git"))
    labels = verify.LABELS
    procs, workers, pairs = {}, {}, []
    with ExitStack() as stack:
        for label, source in zip(labels, (original, candidate), strict=True):
            for name, sha in info["variants"][label]["libraries"].items():
                dst = source / "vllm" / name
                shutil.copyfile(cache / label / "vllm" / name, dst)
                assert verify.digest(dst) == sha
            proc = stack.enter_context(resident(source, temp / ("model-" + label)))
            procs[label] = proc
            worker = json.loads(proc.stdout.readline())
            pid = worker.pop("pid")
            reference = json.loads((EVIDENCE / f"{label}.json").read_text())
            assert worker == reference["worker"] and worker["threads"] == 3, worker
            assert reference["config"] == request.CONFIG and reference["requests"] == expected["requests"]
            assert worker["sha256"] == info["variants"][label]["libraries"][worker["extension"]]
            workers[label] = dict(worker, pid=pid, stopped_processes=pause(proc, pid))

        def turn(label):
            proc = procs[label]
            os.killpg(proc.pid, signal.SIGCONT)
            print("run", file=proc.stdin, flush=True)
            data = json.loads(proc.stdout.readline())
            data["stopped_processes"] = pause(proc, workers[label]["pid"])
            assert data["token_ids"] == tokens and min(data["wall_ns"].values()) > 0, data
            return data

        warmup = {label: turn(label) for label in labels}
        for i in range(8):
            order = labels if i % 2 == 0 else labels[::-1]
            pair = dict(order=order)
            for label in order:
                pair[label] = turn(label)
            pairs.append(pair)
            print(pair, flush=True)

    result = dict(status="measured", vllm=request.REV, scope="two_layers_dummy",
                  workers=workers, warmup=warmup, pairs=pairs, summary_ns=summary(pairs))
    (out / "timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary_ns"])


if __name__ == "__main__":
    if not __debug__ or os.getenv("ONEDNN_VERBOSE") or os.getenv("DNNL_VERBOSE"):
        raise RuntimeError("enable assertions and disable oneDNN logging")
    paths = [Path(p).resolve() for p in sys.argv[1:]]
    if len(paths) == 1:
        drive(paths[0])
    else:
        main(*paths)

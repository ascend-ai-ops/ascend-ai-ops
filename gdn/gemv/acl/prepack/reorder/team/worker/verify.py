# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""python verify.py CACHE TEMP RESULTS

Validate the cached build against the committed manifest before loading code.
Run request.py twice in independent processes with the same pinned Python tree.
Accept matching feedback, tokens and all 12 projection pairs before checking
the four handlers' actual oneDNN layout transitions. No timing or model download.
"""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import torch

from request import CONFIG, PROJECTIONS, REV, verify

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from build import SOURCES, checkout, digest, run

LABELS = ("original", "candidate")
WEIGHTS = tuple(f"{k}x{n}" for _, k, n in PROJECTIONS) * 2
P, D = "BA4b4a", "BA16a32b2a"


def authenticate(cache, out):
    manifest = (HERE / "build/evidence/aarch64/build.json").read_bytes()
    if (cache / "build.json").read_bytes() != manifest:
        raise RuntimeError("build.json differs from the archived Arm build")
    info = json.loads(manifest)
    assert info["sources"] == SOURCES and SOURCES["vllm-project/vllm"] == REV
    assert info["compile"] == digest(HERE / "compile.py")
    assert info["torch"] == torch.__version__ == "2.14.0+cpu"
    assert info["arch"] == platform.machine() == "aarch64"
    caps = torch.cpu.get_capabilities()
    sve = caps.get("sve_max_length") if caps.get("sve") and caps.get("bf16") else None
    target = f"_C_SVE{sve}" if sve in (128, 256) else "_C"
    assert info["target"] == target and info["sve"] == sve
    original, candidate = (info["variants"][label]["libraries"] for label in LABELS)
    assert original.keys() == candidate.keys() and len(original) == 3
    assert {name.split(".")[0] for name in original} == {target, "spinloop", "fs_io_C"}
    assert [n.split(".")[0] for n in original if original[n] != candidate[n]] == [target]
    for label in LABELS:
        for name, sha in info["variants"][label]["libraries"].items():
            assert Path(name).name == name and name.endswith(".so")
            library = cache / label / "vllm" / name
            assert not library.is_symlink() and digest(library) == sha, library
    (out / "build.json").write_bytes(manifest)
    return info


def invoke(label, cache, temp, out, source, info):
    libraries = info["variants"][label]["libraries"]
    for name, sha in libraries.items():
        dst = source / "vllm" / name
        # Replace the inode instead of truncating a previously mapped library.
        staged = dst.with_suffix(".next")
        shutil.copyfile(cache / label / "vllm" / name, staged)
        assert digest(staged) == sha
        staged.replace(dst)

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (source, HERE))),
               ONEDNN_VERBOSE="1", PIP_NO_INDEX="1")
    log, result = temp / f"{label}.log", out / f"{label}.json"
    with log.open("w") as f:
        proc = subprocess.run([sys.executable, "-u", HERE / "request.py", temp / label, result],
                              cwd=temp, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        print("\n".join(log.read_text(errors="replace").splitlines()[-120:]), file=sys.stderr)
        proc.check_returncode()
    report = json.loads(result.read_text())
    worker = report["worker"]
    assert worker["extension"].split(".")[0] == info["target"]
    assert worker["sha256"] == libraries[worker["extension"]]
    assert report["status"] == "verified" and report["vllm"] == REV and report["config"] == CONFIG
    assert [len(r["token_ids"]) for r in report["requests"]] == [2, 1]
    verify(report, report["requests"])
    print(label, worker, report["requests"], flush=True)
    return report


def observe(log, output):
    # Match the complete weight dimensions, excluding attention, GDN and lm_head.
    # Keep the primitive descriptors and ordering, dropping the elapsed-time field.
    ops = []
    with log.open(errors="replace") as lines:
        for line in lines:
            _, marker, tail = line.partition("primitive,exec,cpu,")
            if not marker or "bf16" not in tail:
                continue
            op = tail.rsplit(",", 1)[0]
            shape = op.rsplit(",", 1)[-1]
            if ((op.startswith("matmul,") and shape.split(":")[-1] in WEIGHTS)
                    or (op.startswith("reorder,") and shape in WEIGHTS)):
                ops.append(op)
    output.write_text("".join(f"primitive,exec,cpu,{op}\n" for op in ops))
    return ops


def compare(ops, events):
    left, right = ops
    mm, nn = [[op for op in seq if op.startswith("matmul,")] for seq in ops]
    old, new = [[op for op in seq if op.startswith("reorder,")] for seq in ops]
    tags = (("ba", P), (P, D), (D, P))
    expected = [(src, dst, shape) for src, dst in tags for shape in WEIGHTS]
    checks = dict(
        same_primitives=mm == nn and len(mm) == 12,
        layouts=len(mm) == 12 and all(
            f"wei:bf16:a:blocked:{D if e['m'] == 1 else P}::f0" in op
            and op.endswith(f",{e['m']}x{e['k']}:{e['k']}x{e['n']}")
            for op, e in zip(mm, events, strict=True)),
        baseline=len(old) == 12 and all(
            f"src:bf16::blocked:{src}::f0 dst:bf16::blocked:{dst}::f0" in op
            and op.endswith("," + shape)
            for op, (src, dst, shape) in zip(old, expected, strict=True)),
        # Each baseline transition immediately precedes its handler's matmul.
        order=left == old[:4] + mm[:4] + [op for pair in zip(old[4:], mm[4:]) for op in pair],
        only_initial=len(new) == 4 and right == old[:4] + nn,
    )
    return dict(status="verified" if all(checks.values()) else "unmatched", checks=checks,
                equal_projections=len(events), matmuls=[len(mm), len(nn)], reorders=[len(old), len(new)])


def main(cache, temp, out):
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise RuntimeError("use CPython 3.12 with assertions enabled")
    info = authenticate(cache, out)
    temp.mkdir(parents=True)
    source = checkout(temp, "vllm-project/vllm")
    assert digest(source / "csrc/cpu/dnnl_helper.cpp") == info["variants"]["original"]["source"]
    shutil.copyfile(source / "LICENSE", out / "LICENSE.vllm")
    if (source / "NOTICE").exists():
        shutil.copyfile(source / "NOTICE", out / "NOTICE.vllm")
    # Create CPU package metadata only. Installing the full upstream package
    # would resolve server SDKs and rebuild the native extensions.
    run(sys.executable, "setup.py", "egg_info", cwd=source,
        env=dict(os.environ, VLLM_TARGET_DEVICE="cpu", PIP_NO_INDEX="1"))
    assert (source / "vllm.egg-info/PKG-INFO").is_file()
    a, b = [invoke(label, cache, temp, out, source, info) for label in LABELS]
    for key in ("requests", "forwards", "events"):
        assert a[key] == b[key], f"worker mismatch in {key}"
    assert a["worker"] == dict(b["worker"], sha256=a["worker"]["sha256"]), "worker settings differ"
    traces = [observe(temp / f"{n}.log", out / f"{n}.txt") for n in LABELS]
    result = compare(traces, a["events"])
    result.update(vllm=REV, requests=a["requests"], equal_forwards=len(a["forwards"]))
    print(result)
    (out / "worker.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))

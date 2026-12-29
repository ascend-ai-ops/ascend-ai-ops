"""Generate only the opt-in zero-first-page kernel, using the pinned A2 compiler."""
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

import tilelang
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from emit import CALLER, KERNEL, PATCH, PATCHED_SHA, PINNED, RAW_SHA, call_arguments, prepare, sha

GENERATED = HERE.parent / "generated"
FIRST = HERE / "first.patch"
FIRST_SHA = "30e592976a62ce0a9685e80c83f2ae2aaf835ac9f07a16c2a32ef66cd485fc9b"


def archive():
    baseline = json.loads((GENERATED / platform.machine() / "history.json").read_text())
    assert baseline["repo"] == PINNED["repo"] and baseline["rev"] == PINNED["rev"]
    assert baseline["platform"] == "A2" and not baseline["device_compile"]
    assert baseline["arch"] == platform.machine()
    assert baseline["version"] == importlib.metadata.version("tilelang")
    assert baseline["raw_sha256"] == RAW_SHA and baseline["patched_sha256"] == PATCHED_SHA
    assert baseline["patch_sha256"] == sha(PATCH.read_bytes())
    old = baseline["candidate"]
    assert old["sha256"] == sha((GENERATED / "candidate.cc").read_bytes())
    assert old["tir_sha256"] == sha((GENERATED / "candidate.tir").read_bytes())
    return baseline


def emit_first(root, output, old):
    prepare(root)
    subprocess.run(["git", "apply", "--unidiff-zero", PATCH], cwd=root, check=True)
    assert {path: sha((root / path).read_bytes()) for path in RAW_SHA} == PATCHED_SHA
    subprocess.run(["git", "apply", "--unidiff-zero", FIRST], cwd=root, check=True)
    assert sha((root / KERNEL).read_bytes()) == FIRST_SHA
    assert sha((root / CALLER).read_bytes()) == PATCHED_SHA[CALLER]
    shape, options = call_arguments(root / CALLER)
    assert shape == old["shape"] and options == old["options"] == {"single_history": True}
    # Only this offline caller enables the additional contract. The full
    # example cannot guarantee the value domain of its upstream projections.
    options["assume_zero_first"] = True
    spec = importlib.util.spec_from_file_location("history_first", root / KERNEL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    factory = inspect.unwrap(mod.chunk_h_ker)
    assert inspect.signature(factory).parameters["assume_zero_first"].default is False
    func = factory(*shape.values(), **options)
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=mod.pass_configs)):
        artifact = tilelang.lower(func, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called
    code = artifact.kernel_source
    raw = code.encode()
    tir = artifact.device_mod.script().encode()
    (output / "first.cc").write_bytes(raw)
    (output / "first.tir").write_bytes(tir)
    start = raw.index(b'extern "C" __global__')
    end = raw.index(b"void main_kernel_tiling()", start)
    body = raw[start:end]
    lines = [line.strip() for line in body.decode().splitlines()]
    copies = [line for line in lines if "tl::ascend::copy_" in line]
    events = [line for line in lines if "CrossCore" in line]
    control = [line for line in lines if line.startswith(("if ", "for ")) or
               "CrossCore" in line or "workspace_1[" in line or "gemm_v0<" in line]
    launch, = re.findall(r"<<<(.+?),nullptr,stream>>>", re.sub(r"\s+", "", code))
    print("first", *control, sep="\n", flush=True)
    return dict(shape=shape, options=options, sha256=sha(raw), tir_sha256=sha(tir),
                kernel_sha256=sha(body), kernel_byte_slice=[start, end], launch=launch,
                ratio_1_2="KERNEL_TYPE_MIX_AIC_1_2" in code and "GetSubBlockIdx()" in code,
                copy_sites=copies, cross_core_sites=events, control_sites=control)


def main(output):
    assert not hasattr(torch, "npu")
    output.mkdir(exist_ok=True, parents=True)
    baseline = archive()
    old = baseline["candidate"]
    with tempfile.TemporaryDirectory() as tmp:
        first = emit_first(Path(tmp), output, old)
    report = {key: baseline[key] for key in ("arch", "repo", "rev", "version", "platform",
                                              "device_compile", "raw_sha256")}
    report.update(history_patch_sha256=baseline["patch_sha256"], patch_sha256=sha(FIRST.read_bytes()),
                  patched_sha256={**PATCHED_SHA, KERNEL: FIRST_SHA},
                  baseline_sha256=old["sha256"], baseline_tir_sha256=old["tir_sha256"], first=first)
    (output / "first.json").write_text(json.dumps(report, indent=2) + "\n")
    assert first["sha256"] != old["sha256"] and first["tir_sha256"] != old["tir_sha256"]
    assert first["launch"] == old["launch"] == "2" and first["ratio_1_2"]
    # Each cross-core site is still needed after the first chunk. Only
    # execution of both ends of event 0 changes, as checked by CPU replay.
    assert first["cross_core_sites"] == old["cross_core_sites"]
    assert sum("workspace_1[" in x for x in first["copy_sites"]) == 2
    assert not any("workspace_3[" in x for x in first["copy_sites"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve())

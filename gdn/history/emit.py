"""Generate A2 AscendC and lowered TIR for the original and single-write chunk_h."""
import ast
import hashlib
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
PINNED = json.loads((HERE.parent / "sources.json").read_text())["tilelang"]
PATCH = HERE / "history.patch"
BASE = "examples/linear_attention_and_rnn/"
KERNEL = BASE + "opt_gdn/opt_gdn_chunk_h.py"
CALLER = BASE + "opt_gdn_full.py"
RAW_SHA = {
    KERNEL: "23a596f862ce70e5b590d6668dd915fe11c6f90fbc04dc0d7a95e8fce24e55bf",
    CALLER: "970940e446222225a7ad6c8ba53358e8ac9cafa94da9c8e655bd0e27997774e7",
}
PATCHED_SHA = {
    KERNEL: "54a7d46ee8c3eff10989ad1ae7e3cc03f0e64ba2bfb36c121873659813569050",
    CALLER: "3f09aaeab6509956c57bf14c7143907ae81136dea6b472f72433cbcebb844993",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root):
    for path, digest in RAW_SHA.items():
        url = f"https://raw.githubusercontent.com/{PINNED['repo']}/{PINNED['rev']}/{path}"
        data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
        if sha(data) != digest:
            raise ValueError(f"source mismatch: {path}")
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data.replace(b"\r\n", b"\n"))


def call_arguments(caller):
    # Do not import the top-level example. Its module body runs the NPU model.
    tree = ast.parse(caller.read_text())
    config, = [node.value for node in tree.body if isinstance(node, ast.Assign)
               and ast.unparse(node.targets[0]) == "test_configs"]
    shape, = ast.literal_eval(config)
    assert shape == (1, 2, 1024, 128, 128, 128, 128, 128)
    call, = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "chunk_h_ker"]
    names = [arg.id for arg in call.args]
    assert names == ["B", "H", "L", "DK", "DV", "C", "BK", "BV"]
    return dict(zip(names, shape)), {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}


def emit(root, output, label):
    shape, options = call_arguments(root / CALLER)
    assert options == ({"single_history": True} if label == "candidate" else {})
    name = "history_" + label
    spec = importlib.util.spec_from_file_location(name, root / KERNEL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    # The decorated wrapper would proceed to device compilation. Stop at its
    # PrimFunc, using the caller's positional arguments and actual pass config.
    func = inspect.unwrap(mod.chunk_h_ker)(*shape.values(), **options)
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=mod.pass_configs)):
        artifact = tilelang.lower(func, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called
    code, tir = artifact.kernel_source, artifact.device_mod.script()
    (output / f"{label}.cc").write_text(code)
    (output / f"{label}.tir").write_text(tir)
    lines = [line.strip() for line in code.splitlines()]
    copies = [line for line in lines if "copy_ub_to_gm<" in line or "copy_gm_to_l1<" in line]
    events = [line for line in lines if "CrossCore" in line]
    launch, = re.findall(r"<<<(.+?),nullptr,stream>>>", re.sub(r"\s+", "", code))
    print(label, *copies, *events, sep="\n", flush=True)
    return dict(sha256=sha(code.encode()), tir_sha256=sha(tir.encode()), shape=shape, options=options,
                launch=launch, copy_sites=copies, cross_core_sites=events,
                ratio_1_2="KERNEL_TYPE_MIX_AIC_1_2" in code and "GetSubBlockIdx()" in code)


def main(output):
    assert not hasattr(torch, "npu")
    output.mkdir(parents=True, exist_ok=True)
    report = dict(arch=platform.machine(), repo=PINNED["repo"], rev=PINNED["rev"],
                  version=importlib.metadata.version("tilelang"), platform="A2", device_compile=False,
                  raw_sha256=RAW_SHA, patch_sha256=sha(PATCH.read_bytes()))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepare(root)
        original = report["original"] = emit(root, output, "original")
        subprocess.run(["git", "apply", "--unidiff-zero", PATCH], cwd=root, check=True)
        report["patched_sha256"] = {path: sha((root / path).read_bytes()) for path in RAW_SHA}
        assert report["patched_sha256"] == PATCHED_SHA
        candidate = report["candidate"] = emit(root, output, "candidate")
    (output / "history.json").write_text(json.dumps(report, indent=2) + "\n")
    assert original["sha256"] != candidate["sha256"]
    assert original["launch"] == candidate["launch"] == "2"
    assert original["ratio_1_2"] and candidate["ratio_1_2"]
    assert original["cross_core_sites"] == candidate["cross_core_sites"]
    assert any("WaitFlag" in x and "(3)" in x for x in original["cross_core_sites"])
    assert any("SetFlag" in x and "PIPE_MTE3" in x and "(3)" in x for x in original["cross_core_sites"])
    for item in (original, candidate):
        copies = item["copy_sites"]
        scratch = [x for x in copies if "workspace_3[" in x]
        assert len(scratch) == (2 if item is original else 0), scratch
        assert sum("copy_gm_to_l1<" in x and "S[" in x for x in copies) == int(item is candidate)
        assert sum("copy_ub_to_gm<" in x and re.search(r"\bS\[", x) is not None for x in copies) == 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve())

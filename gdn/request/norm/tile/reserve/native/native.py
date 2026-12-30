# SPDX-License-Identifier: MIT
"""Load a private Ascend target built from the real C++ sources against the wheel."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RESERVE = HERE.parent
SCRATCH = RESERVE.parent / "scratch"
sys.path.insert(0, str(SCRATCH))
import emit

ARCH = platform.machine()
TARGET = "target.build.tilelang_ascend"
PLUGIN = TARGET + "_gdn_reserve"
ATTRIBUTE = "tl.gdn_norm_16x128_ub"
SOURCES = {
    "tilelang": ("tile-ai/tilelang-ascend", emit.RELEASE),
    "tvm": ("tile-ai/tvm", "c2921fdaf795b1103d21abc962e83a209c7258d7"),
    "dmlc": ("dmlc/dmlc-core", "09511cf9fe5ff103900a5eafb50870dc84cc17c8"),
    "dlpack": ("dmlc/dlpack", "e2bdd3bee8cb6501558042633fa59144cc8b7f5f"),
}


def acquire(root, prior):
    for name, (repo, rev) in SOURCES.items():
        out = root / name
        out.mkdir()
        url = f"https://codeload.github.com/{repo}/tar.gz/{rev}"
        tar = root / (name + ".tar.gz")
        subprocess.run(["curl", "--retry", "3", "--max-time", "90", "-fsSL", url, "-o", tar], check=True)
        subprocess.run(["tar", "-xzf", tar, "--no-same-owner", "--strip-components=1", "-C", out],
                       check=True)
    src = root / "tilelang"
    target = src / "src/target"
    codegen = target / "codegen_ascend.cc"
    assert emit.blob(codegen.read_bytes()) == prior["codegen_blob"]
    delta = RESERVE / "codegen.patch"
    assert emit.sha(delta) == prior["patch_sha256"]
    subprocess.run(["git", "apply", "--whitespace=error", delta], cwd=src, check=True)
    assert emit.sha(codegen) == prior["codegen_sha256"]
    # Give the private module its own registry key. Never register the same
    # global twice during the shared library's static initialization.
    rt = target / "rt_mod_ascend.cc"
    old = f'TVM_REGISTER_GLOBAL("{TARGET}")'
    text = rt.read_text()
    assert text.count(old) == 1
    rt.write_text(text.replace(old, f'TVM_REGISTER_GLOBAL("{PLUGIN}")'))
    return codegen, rt


def cxx_abi(lib):
    # A stripped wheel may hide the constructor. Its AllocVarID reference
    # still exposes whether the imported TVM method returns a new-ABI string.
    symbols = subprocess.check_output(["nm", "-D", "-C", lib], text=True)
    abis = {"__cxx11" in s for s in symbols.splitlines()
            if "CodeGenTileLangAscend::CodeGenTileLangAscend(" in s}
    abis.update("[abi:cxx11]" in s for s in symbols.splitlines()
                if "CodeGenSourceBase::AllocVarID" in s)
    assert len(abis) == 1
    return int(abis.pop())


def compile_plugin(root, files, tilelang, report, checkpoint):
    tvm = tilelang.tvm
    tvmlib = Path(tvm._ffi.base._LIB._name).resolve(strict=True)
    tllib = Path(tilelang._LIB_PATH).resolve(strict=True)
    abi = cxx_abi(tllib)
    report.update(abi=abi, libs={p.name: emit.sha(p) for p in (tllib, tvmlib)},
                  units={p.name: emit.sha(p) for p in files})
    includes = [root / "tvm/include", root / "tvm/src", root / "dlpack/include", root / "dmlc/include"]
    assert all(p.is_dir() for p in includes)
    # Distinct names prevent the dynamic linker from resolving virtual methods
    # or the builder to the stock generator that Python loaded first.
    flags = ["-std=c++17", "-O1", "-fPIC", "-fmax-errors=6",
             f"-D_GLIBCXX_USE_CXX11_ABI={abi}", "-DDMLC_USE_LOGGING_LIBRARY=<tvm/runtime/logging.h>",
             "-D__STDC_FORMAT_MACROS=1", "-DPICOJSON_USE_INT64", "-DTILE_LANG_EXPORTS",
             "-DCodeGenTileLangAscend=CodeGenTileLangAscendGdn",
             "-DBuildTileLangAscend=BuildTileLangAscendGdn"]
    objects = []
    for source in files:
        checkpoint("compiling " + source.name)
        obj = root / (source.stem + ".o")
        subprocess.run(["g++", *flags, *[f"-I{p}" for p in includes], "-c", source, "-o", obj], check=True)
        print("compiled", source.name, flush=True)
        objects.append(obj)
    out = root / "gdn_backend.so"
    checkpoint("linking")
    subprocess.run(["g++", "-shared", "-Wl,-z,defs", *objects, tllib, tvmlib,
                    f"-Wl,-rpath,{tllib.parent}", f"-Wl,-rpath,{tvmlib.parent}", "-o", out], check=True)
    checkpoint("loading")
    assert tvm._ffi.get_global_func(PLUGIN, allow_missing=True) is None
    handle = ctypes.CDLL(str(out), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    return handle, tvm._ffi.get_global_func(PLUGIN)


def describe(fn):
    attrs = fn.attrs
    result = {"flag": int(attrs[ATTRIBUTE]), "platform": str(attrs["npu_platform"])}
    assert result == {"flag": 1, "platform": "A2"}
    offsets, sizes = attrs["address_map"], attrs["size_map"]
    assert len(offsets) == len(sizes) == 14
    result["layout"] = sorted((str(v.name), int(offsets[v]), int(sizes[v])) for v in offsets)
    assert ("tmp_ub", 33600, 4096) in result["layout"]
    assert max(off + size for _, off, size in result["layout"]) == 58304
    return result


def lower(tilelang, mod, output, reference, label, tokens, expected, candidate):
    fn = mod.build(tokens).with_attr(ATTRIBUTE, 1)
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=mod.PASS_CONFIGS)):
        artifact = tilelang.lower(fn, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called
    metadata = describe(artifact.device_mod["main"])
    code = artifact.kernel_source.encode()
    capacity = 58304 if candidate else 196352
    assert code.count(f"pipe.InitBuffer(ascend_ub, {capacity});".encode()) == 1
    actual = hashlib.sha256(code).hexdigest()
    if candidate:
        (output / (label + ".cc")).write_bytes(code)
    assert actual == expected and code == (reference / (label + ".cc")).read_bytes(), (label, actual, expected)
    return dict(sha256=actual, tokens=tokens, ub_bytes=capacity, **metadata)


def main(root, output):
    scratch = SCRATCH / "evidence"
    generated = RESERVE / "evidence/generated"
    prior = RESERVE / "evidence" / ARCH / "reserve.json"
    record = json.loads(prior.read_text())
    tile = scratch / ARCH / "tile.json"
    baseline = json.loads(tile.read_text())
    assert emit.sha(tile) == record["tile_sha256"] and baseline["arch"] == record["arch"] == ARCH
    report = dict(arch=ARCH, sources=SOURCES, prior=emit.sha(prior), device_compile=False,
                  reused_consumers=True, wheel={}, native={}, target=TARGET, plugin=PLUGIN)

    def checkpoint(stage):
        report["stage"] = stage
        (output / "native.json").write_text(json.dumps(report, indent=2) + "\n")
        print(stage, flush=True)

    checkpoint("loading pinned wheel and scratch source")
    metadata = dict(release=emit.RELEASE, version=baseline["version"])
    tilelang, mod, _ = emit.prepare(root, root / "includes", metadata)
    assert all(baseline[k] == v for k, v in metadata.items())
    report["template"] = metadata["template_sha256"]
    tvm = tilelang.tvm
    original = tvm._ffi.get_global_func(TARGET)
    shapes = (("prefill", 64), ("decode", 1))
    for label, tokens in shapes:
        checkpoint("wheel " + label)
        report["wheel"][label] = lower(tilelang, mod, output, scratch, label, tokens,
                                       record["kernels"][label]["baseline_sha256"], False)
    checkpoint("acquiring pinned headers")
    files = acquire(root, record)
    handle, native = compile_plugin(root, files, tilelang, report, checkpoint)
    assert handle
    observed = []

    def invoke(ir_module, target, platform_name):
        observed.append(describe(ir_module["main"]))
        return native(ir_module, target, platform_name)

    tvm._ffi.register_func(TARGET, invoke, override=True)
    try:
        for label, tokens in shapes:
            checkpoint("native " + label)
            item = lower(tilelang, mod, output, generated, label, tokens,
                         record["kernels"][label]["sha256"], True)
            assert observed[-1]["layout"] == item["layout"] == report["wheel"][label]["layout"]
            report["native"][label] = item
    finally:
        tvm._ffi.register_func(TARGET, original, override=True)
    assert len(observed) == len(shapes)
    report["native_calls"] = len(observed)
    checkpoint("verified")


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]).resolve())

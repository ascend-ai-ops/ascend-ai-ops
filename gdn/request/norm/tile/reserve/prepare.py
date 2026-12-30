# SPDX-License-Identifier: MIT
"""Feed the archived planner maps through the pinned C++ PreFunctionBody."""
import ast
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parent / "scratch"
ARCHIVE = SCRATCH / "evidence"
sys.path.insert(0, str(SCRATCH))
import bridge

emit = bridge.emit
SOURCE = Path("src/target/codegen_ascend.cc")
BLOB = "fe969cd501464375cf839f1e4dda99f78f7ea5e2"


def stage(root):
    arch = platform.machine()
    record = ARCHIVE / arch
    manifest = json.loads((record / "tile.json").read_text())
    assert manifest["arch"] == arch and manifest["release"] == emit.RELEASE
    assert manifest["repo"] == "tile-ai/tilelang-ascend"
    for relative, blob in ((SOURCE, BLOB), (Path("src") / emit.HEADER, emit.BLOB)):
        url = f"https://raw.githubusercontent.com/tile-ai/tilelang-ascend/{emit.RELEASE}/{relative}"
        raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
        assert emit.blob(raw) == blob
        out = root / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
    for filename in (HERE / "codegen.patch", SCRATCH / "common.patch"):
        subprocess.run(["git", "apply", "--whitespace=error", filename], check=True, cwd=root)
    original = root / "src"
    shutil.copyfile(emit.LICENSE, original / emit.LICENSE.name)
    shutil.copyfile(record / "tile.json", original / "tile.json")
    header = (original / emit.HEADER).read_bytes()
    start = header.index(b"template <typename T>\nCATLASS_DEVICE void brcb(")
    end = header.index(b"template <typename T>\nCATLASS_DEVICE void\nmul_mask(", start)
    (original / "scale.inc").write_bytes(header[start:end])
    # The scratch bridge verifies the pinned header, patch and license again.
    codegen = (root / SOURCE).read_text()
    constants = codegen[codegen.index("#define ASCEND_A2A3_L0A_SIZE"):codegen.index("std::string getType(")]
    start = codegen.index("static int GdnNormUBBytes(")
    end = codegen.index("void CodeGenTileLangAscend::VisitExpr_(const SelectNode", start)
    (root / "codegen.inc").write_text(constants + codegen[start:end])
    subprocess.run(["g++", "-std=c++17", "-O2", "-I", root, HERE / "emitter.cc", "-o", root / "emit"],
                   check=True)
    return original, manifest


def inputs(tir, code, item):
    # Parse only the dictionaries and constant allocations. Never execute TIR text.
    attrs, = [n.args[0] for n in ast.walk(ast.parse(tir)) if isinstance(n, ast.Call)
              and ast.unparse(n.func) == "T.func_attr"]
    fields = {k.value: v for k, v in zip(attrs.keys, attrs.values, strict=True)}
    assert fields["npu_platform"].value == "A2"

    def mapping(name):
        v = fields[name]
        out = {k.id: n.value for k, n in zip(v.keys, v.values, strict=True)}
        assert len(out) == len(v.keys) == 14
        return out

    offsets, sizes = mapping("address_map"), mapping("size_map")
    allocs = re.findall(r'(\w+) = T\.allocate\(\[(\d+)\], "(\w+)", "([\w.]+)"\)', tir)
    views = re.findall(r"auto (\w+) = ascend_ub\.GetWithOffset<(\w+)>\((\d+), (\d+)\)", code)
    assert len(allocs) == tir.count("T.allocate(") == len(views) == 14
    assert set(offsets) == set(sizes) == {a[0] for a in allocs}
    params = re.findall(r"AscendC::GlobalTensor<(\w+)> (\w+);", code)
    args = [f"{handle} {var} {dtype}" for (dtype, var), handle in zip(params, item["gm_handles"], strict=True)]
    assert len(args) == 4
    lines = []
    for (var, n, ty, scope), (alias, dtype, count, pos) in zip(allocs, views, strict=True):
        cpp, unit = {"bfloat16": ("bfloat16_t", 2), "float32": ("float", 4), "uint8": ("uint8_t", 1)}[ty]
        assert (alias, dtype, int(count), int(pos)) == (var, cpp, int(n), offsets[var])
        assert sizes[var] == unit * int(n) and scope == "shared.ub"
        lines.append(f"{var} {scope} {offsets[var]} {sizes[var]}")
    return "\n".join([*args, *lines]) + "\n"


def generate(root, folder, original, name, item):
    for ext, key in ((".cc", "sha256"), (".tir", "tir_sha256")):
        p = ARCHIVE / (name + ext)
        assert emit.sha(p) == item[key]
        shutil.copyfile(p, original / p.name)
    code = (original / (name + ".cc")).read_text()
    tir = (original / (name + ".tir")).read_text()
    args = inputs(tir, code, item)

    def run(flag, data):
        return subprocess.check_output([root / "emit"], text=True, input=f"{flag} A2 cv_1_2\n" + data)

    left = code.index("  KERNEL_TASK_TYPE_DEFAULT")
    right = code.index("  auto cid = AscendC::GetBlockIdx();")
    baseline = run(0, args)
    assert baseline == code[left:right]
    # One drift test targets the non-user allocation that is easy to omit.
    drift = args.replace("tmp_ub shared.ub 33600 4096", "tmp_ub shared.ub 33600 4128")
    assert drift != args and run(1, drift) == baseline
    candidate = run(1, args)
    assert candidate.count("pipe.InitBuffer(ascend_ub, 58304);") == 1
    assert candidate.replace("ascend_ub, 58304", "ascend_ub, 196352") == baseline
    src = folder / (name + ".cc")
    src.write_text(code[:left] + candidate + code[right:])
    return dict(sha256=emit.sha(src), baseline_sha256=item["sha256"], tir_sha256=item["tir_sha256"],
                inputs=args.splitlines(), reservations=2*item["tokens"], drift_fell_back=True)

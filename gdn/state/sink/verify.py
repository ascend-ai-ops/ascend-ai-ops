"""Apply the pinned backend patch and test its actual C++ helper on archived IR."""
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
TRITON = json.loads((HERE.parents[1] / "sources.json").read_text())["triton"]
PREFIX = Path(os.environ.get("MLIR_PREFIX", "/usr/lib/llvm-19"))
OPT = PREFIX / "bin/mlir-opt"
PATCH = HERE / "cold-fill.patch"
PIPELINE = "builtin.module(func.func(control-flow-sink))"

# Use the new header from git apply, not a copy of the transform. Save the
# pass result before undoing only the permitted moves on the verifier's IR.
DRIVER = r"""
#include "ascend/include/TritonToLinalg/GdnColdFillSink.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

static std::string render(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream out(text);
  module.print(out);
  return out.str();
}

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, bufferization::BufferizationDialect,
                  func::FuncDialect, linalg::LinalgDialect, memref::MemRefDialect,
                  scf::SCFDialect, tensor::TensorDialect>();
  MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects(); // Preserve the opaque hacc.target attribute.
  auto module = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!module || failed(verify(*module))) return 3;
  const std::string before = render(*module);
  const llvm::StringRef arch(argv[2]);
  const bool expectMove = llvm::StringRef(argv[3]) == "sink";
  Operation *zero = nullptr, *empty = nullptr, *fill = nullptr, *next = nullptr;
  Region *cold = nullptr;
  if (expectMove) {
    auto fn = module->lookupSymbol<func::FuncOp>("_gather_ssm_states_kernel");
    if (!fn || fn.empty()) return 4;
    auto &entry = fn.getBody().front();
    auto branches = entry.getOps<scf::IfOp>();
    auto fills = entry.getOps<linalg::FillOp>();
    if (!llvm::hasSingleElement(branches) || !llvm::hasSingleElement(fills)) return 5;
    cold = &(*branches.begin()).getElseRegion();
    fill = (*fills.begin()).getOperation();
    zero = fill->getOperand(0).getDefiningOp();
    empty = fill->getOperand(1).getDefiningOp();
    next = fill->getNextNode();
    if (!zero || !empty || !next || zero->getNextNode() != empty ||
        empty->getNextNode() != fill) return 6;
  }

  if (arch != "off" && failed(triton::sinkGdnColdFill(*module, arch))) return 7;
  if (failed(verify(*module))) return 8;
  const std::string result = render(*module);
  if (expectMove) {
    if (fill->getParentRegion() != cold || empty->getParentRegion() != cold)
      return 9;
    // Reconstruct the input order. A change to any load, cast, index,
    // predicate or store (including its SSA operands) must fail the comparison.
    for (Operation *op : {zero, empty, fill})
      op->moveBefore(next);
  }
  if (failed(verify(*module)) || render(*module) != before) return 10;
  llvm::outs() << result << "\n";
}
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(tmp):
    compiler = "third_party/ascend/backend/compiler.py"
    binding = "third_party/ascend/triton_ascend.cc"
    for path in (compiler, binding):
        dest = tmp / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{TRITON['repo']}/{TRITON['rev']}/{path}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "45", url, "-o", dest], check=True)
        data = dest.read_bytes()
        if path == compiler:
            assert sha(data) == TRITON["sha256"][path]
        else:
            # Git blob id recorded at the pinned revision.
            blob = f"blob {len(data)}\0".encode() + data
            assert hashlib.sha1(blob).hexdigest() == "f5b032e24aab866931a8bb9201e744abda8a544f"
    subprocess.run(["git", "apply", "--whitespace=error", PATCH], cwd=tmp, check=True)
    tree = ast.parse((tmp / compiler).read_text())
    options = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NPUOptions")
    flag = next(n for n in options.body if isinstance(n, ast.AnnAssign)
                and n.target.id == "enable_gdn_cold_fill_sink")
    assert {k.arg: ast.literal_eval(k.value) for k in flag.value.keywords} == dict(default=False, kw_only=True)
    # The normal option hash serializes values as strings. Reject "True"
    # before it can share a key with a boolean but take a different branch.
    init = next(f for f in options.body if getattr(f, "name", None) == "__post_init__")
    assert isinstance(init.body[0], ast.If)
    guard = compile(ast.Module(body=init.body[:1], type_ignores=[]), str(tmp / compiler), "exec")
    for value in (False, True, "False", "True", 1, None):
        try:
            exec(guard, {"self": SimpleNamespace(enable_gdn_cold_fill_sink=value)})
        except TypeError as error:
            assert type(value) is not bool and "enable_gdn_cold_fill_sink" in str(error)
        else:
            assert type(value) is bool
    driver = tmp / "driver.cc"
    driver.write_text(DRIVER)
    exe = tmp / "sink"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", tmp / "third_party",
                    "-I", PREFIX / "include", driver, "-L", PREFIX / "lib",
                    f"-Wl,-rpath,{PREFIX}/lib", "-lMLIR", "-lLLVM", "-o", exe], check=True)
    return exe


def check(exe, src, move):
    options = [OPT, "--allow-unregistered-dialect", "--verify-each", src]
    original = subprocess.check_output(options).strip()
    for arch in ("off", "Ascend910B1"):
        assert subprocess.check_output([exe, src, arch, "keep"]).strip() == original, (src, arch)
    result = subprocess.check_output([exe, src, "Ascend910B2", "sink" if move else "keep"]).strip()
    if move:
        reference = subprocess.check_output([*options, f"--pass-pipeline={PIPELINE}"]).strip()
        assert result != original and result == reference, src
        hot, cold = result.split(b"} else {")
        outer, hot = hot.split(b"scf.if")
        for op in (b"linalg.fill", b"tensor.empty"):
            assert op not in outer + hot and cold.count(op) == 1, (src, op)
        assert b"memref.load" in hot and b"memref.copy" in hot
        assert b"memref.load" not in cold and b"memref.copy" not in cold
        assert (b"arith.truncf" in hot) == ("-cast-" in src.name)
        assert all(arm.count(b"bufferization.materialize_in_destination") == 1 for arm in (hot, cold))
    else:
        assert result == original, src
    return result + b"\n"


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    runs = [json.loads((EVIDENCE / arch / "lower.json").read_text()) for arch in ("aarch64", "x86_64")]
    report = dict(arch=platform.machine(), rev=TRITON["rev"], target="Ascend910B2",
                  patch_sha256=sha(PATCH.read_bytes()), pipeline=PIPELINE,
                  mlir=subprocess.check_output([OPT, "--version"], text=True).strip(),
                  compiled="GdnColdFillSink.h", variants={})
    with tempfile.TemporaryDirectory() as work:
        exe = prepare(Path(work))
        report["strict_boolean_guard"] = True
        for version in ("original", "candidate"):
            for dtype in ("fp32", "cast"):
                name = f"{version}-{dtype}-gather"
                src = EVIDENCE / "ir" / (name + ".mlir")
                digest = sha(src.read_bytes())
                assert all(run["variants"][name]["adapter_sha256"] == digest for run in runs), name
                move = version == "candidate"
                result = check(exe, src, move)
                (folder / src.name).write_bytes(result)
                report["variants"][name] = dict(input_sha256=digest, output_sha256=sha(result),
                                                disabled_unchanged=True, other_target_unchanged=True,
                                                fill_sunk=move, restored_ir_equal=True,
                                                matches_mlir_opt=move if move else None)
                print(name, report["variants"][name], flush=True)
    (folder / "sink.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    main(Path(sys.argv[1]))

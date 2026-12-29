// SPDX-License-Identifier: MIT
#include "ascend/include/TritonToLinalg/GdnBroadcast.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

static std::string render(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream);
  stream.flush();
  return text;
}

int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  llvm::StringRef arch(argv[2]), expectation(argv[3]);
  if (expectation != "keep" && expectation != "merge")
    return 2;
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, bufferization::BufferizationDialect,
                  func::FuncDialect, linalg::LinalgDialect, math::MathDialect,
                  memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect>();
  MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects();
  auto module = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!module || failed(verify(*module)))
    return 3;
  auto before = render(*module);
  bool changed = arch != "off" && triton::foldGdnBroadcast(*module, arch);
  if (failed(verify(*module)))
    return 4;
  auto after = render(*module);
  if (changed != (expectation == "merge") || changed != (before != after))
    return 5;
  if (arch != "off" && (triton::foldGdnBroadcast(*module, arch) ||
                        failed(verify(*module)) || render(*module) != after))
    return 6;
  llvm::outs() << after << "\n";
}

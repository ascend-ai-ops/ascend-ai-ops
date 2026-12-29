// SPDX-License-Identifier: MIT
#include "ascend/include/TritonToLinalg/SingleDecodeStores.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, bufferization::BufferizationDialect,
                  func::FuncDialect, linalg::LinalgDialect, memref::MemRefDialect,
                  scf::SCFDialect, tensor::TensorDialect>();
  MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects();
  auto module = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!module || failed(verify(*module)))
    return 3;
  llvm::StringRef arch(argv[2]);
  bool expected = llvm::StringRef(argv[3]) == "merge";
  bool changed = arch != "off" && triton::combineSingleDecodeStores(*module, arch);
  if (failed(verify(*module)))
    return 4;
  if (expected != changed)
    return 5;
  if (changed && triton::combineSingleDecodeStores(*module, arch))
    return 6;
  module->print(llvm::outs());
  llvm::outs() << "\n";
}

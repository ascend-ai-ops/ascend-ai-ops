// SPDX-License-Identifier: MIT
#pragma once
#include <iterator>
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"

namespace mlir::triton {
namespace single_decode {

using Write = bufferization::MaterializeInDestinationOp;
using View = memref::ReinterpretCastOp;

// Only merge consecutive pairs of (singleton view, materialize), starting
// at offset zero. This never moves a load across any store or crosses a fence.
struct Stores {
  llvm::SmallVector<View, 6> views;
  llvm::SmallVector<Write, 6> writes;
  Value first, tail;

  bool match(Block &block, unsigned argument, unsigned width) {
    Value base = block.getArgument(argument);
    auto type = dyn_cast<MemRefType>(base.getType());
    if (!type || type.getRank() != 1 || !type.getElementType().isInteger(32) ||
        !type.getLayout().isIdentity())
      return false;

    Operation *prev = nullptr;
    for (Operation &op : block) {
      auto view = dyn_cast<View>(&op);
      if (!view || view.getSource() != base)
        continue;
      auto dest = cast<MemRefType>(view->getResult(0).getType());
      unsigned lane = views.size();
      if (lane >= width || !view->hasOneUse() || view->getNumOperands() != 1 ||
          (prev && prev->getNextNode() != view.getOperation()) ||
          dest.getRank() != 1 || dest.getDimSize(0) != 1 ||
          dest.getElementType() != type.getElementType() ||
          view.getStaticOffsets().size() != 1 ||
          view.getStaticOffsets()[0] != static_cast<int64_t>(lane) ||
          view.getStaticSizes()[0] != 1 || view.getStaticStrides()[0] != 1)
        return false;

      auto write = dyn_cast_or_null<Write>(view->getNextNode());
      if (!write || write->getNumOperands() != 2 || write->getNumResults() ||
          write->getOperand(1) != view->getResult(0) ||
          !write->hasAttr("writable") || write->hasAttr("restrict"))
        return false;
      Value data = write->getOperand(0);
      auto tensorType = dyn_cast<RankedTensorType>(data.getType());
      if (!tensorType || tensorType.getRank() != 1 ||
          tensorType.getDimSize(0) != 1 || !tensorType.getElementType().isInteger(32))
        return false;
      // Recover lane zero from a singleton tensor. The remaining lanes
      // must all read the very same splat, available before the first store.
      if (!lane) {
        if (auto put = data.getDefiningOp<tensor::InsertOp>()) {
          if (put.getIndices().size() != 1 ||
              !matchPattern(put.getIndices().front(), m_Zero()))
            return false;
          first = put.getScalar();
        } else if (auto fill = data.getDefiningOp<linalg::FillOp>()) {
          first = fill->getOperand(0);
        } else {
          return false;
        }
      } else {
        auto fill = data.getDefiningOp<linalg::FillOp>();
        if (!fill || fill->getBlock() != &block ||
            !fill->isBeforeInBlock(views.front().getOperation()))
          return false;
        Value scalar = fill->getOperand(0);
        if (tail && tail != scalar)
          return false;
        tail = scalar;
      }
      views.push_back(view);
      writes.push_back(write);
      prev = write.getOperation();
    }
    return views.size() == width && first && tail &&
           static_cast<unsigned>(std::distance(base.use_begin(), base.use_end())) == width;
  }

  void combine() {
    OpBuilder b(views.front());
    Location loc = views.front().getLoc();
    int64_t width = static_cast<int64_t>(views.size());
    Value base = views.front().getSource();
    auto original = cast<MemRefType>(base.getType());
    auto i32 = b.getI32Type();
    auto layout = StridedLayoutAttr::get(b.getContext(), 0, {1});
    auto type = MemRefType::get({width}, i32, layout, original.getMemorySpace());
    Value dest = b.create<View>(loc, type, base, 0, ArrayRef<int64_t>{width},
                                ArrayRef<int64_t>{1});
    Value empty = b.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{width}, i32);
    Value splat = b.create<linalg::FillOp>(loc, ValueRange{tail}, ValueRange{empty})
                      ->getResult(0);
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value data = b.create<tensor::InsertOp>(loc, first, splat, ValueRange{zero});
    // Keep the original materialize operation and its destination attributes.
    writes.front()->setOperand(0, data);
    writes.front()->setOperand(1, dest);
    for (unsigned i = 1; i < writes.size(); ++i)
      writes[i].erase();
    for (auto view : views)
      view.erase();
  }
};

} // namespace single_decode

inline bool combineSingleDecodeStores(ModuleOp module, llvm::StringRef arch) {
  if (arch != "Ascend910B2")
    return false;
  auto fn = module.lookupSymbol<func::FuncOp>("_prepare_single_decode");
  if (!fn || fn.getBody().empty() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.getNumArguments() != 20)
    return false;
  Block &entry = fn.getBody().front();
  single_decode::Stores seq, query, cumulative;
  // After ttadapter: two control parameters, then the twelve kernel pointers.
  if (!seq.match(entry, 7, 4) || !query.match(entry, 8, 6) ||
      !cumulative.match(entry, 10, 2))
    return false;
  seq.combine();
  query.combine();
  cumulative.combine();
  return true;
}
} // namespace mlir::triton

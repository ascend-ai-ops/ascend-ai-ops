// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::triton {
namespace gdn_broadcast {

inline bool isKernel(ModuleOp module, func::FuncOp fn) {
  if (!fn || !llvm::hasSingleElement(module.getBody()->getOperations()) ||
      !llvm::hasSingleElement(fn.getBody()) || fn.getNumArguments() != 19 ||
      fn.getNumResults() != 0)
    return false;
  auto target = module->getAttr("hacc.target");
  if (!target)
    return false;
  // The standalone driver parses HACC as an opaque dialect.
  std::string name;
  llvm::raw_string_ostream os(name);
  target.print(os);
  os.flush();
  if (name != "#hacc.target<\"Ascend910B2\">")
    return false;
  Builder b(module.getContext());
  if (fn->getAttr("global_kernel") != b.getStringAttr("local") ||
      fn->getAttr("mix_mode") != b.getStringAttr("aiv") ||
      fn->getAttr("parallel_mode") != b.getStringAttr("simd") ||
      fn->getAttr("SyncBlockLockArgIdx") != b.getI64IntegerAttr(0) ||
      fn->getAttr("WorkspaceArgIdx") != b.getI64IntegerAttr(1))
    return false;
  for (unsigned i = 0; i < 19; ++i) {
    Type type = fn.getArgument(i).getType();
    if (i < 6) {
      Type element = i < 2 ? Type(b.getI8Type()) : Type(b.getBF16Type());
      if (type != MemRefType::get({ShapedType::kDynamic}, element) ||
          (i >= 2 && fn.getArgAttr(i, "tt.tensor_kind") !=
                         b.getI32IntegerAttr(i == 3 ? 1 : 0)))
        return false;
    } else if (i == 12 ? !type.isF32() : !type.isInteger(i < 10 ? 64 : 32)) {
      return false;
    }
  }
  return true;
}

template <typename Op>
inline bool strict(Op op) {
  return op && op.getFastmath() == arith::FastMathFlags::none &&
         op->getDiscardableAttrDictionary().empty();
}

inline bool broadcast(linalg::BroadcastOp op, int64_t axis, Type src, Type dst) {
  if (!op || op->getNumResults() != 1 || !op->hasOneUse() ||
      !op->getDiscardableAttrDictionary().empty() ||
      op.getDimensions() != ArrayRef<int64_t>{axis} ||
      op.getInput().getType() != src || op.getInit().getType() != dst ||
      op->getResult(0).getType() != dst ||
      !op.getInit().getDefiningOp<tensor::EmptyOp>())
    return false;
  // Also check the identity region hidden by the broadcast assembly format.
  Block &body = op->getRegion(0).front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  return llvm::hasSingleElement(body) && body.getNumArguments() == 2 && yield &&
         yield->getNumOperands() == 1 && yield->getOperand(0) == body.getArgument(0) &&
         yield->getAttrs().empty();
}

inline bool load(Value data, Type sourceType, Value arg, bool sliced) {
  auto ext = data.getDefiningOp<arith::ExtFOp>();
  if (!ext || !ext->getAttrs().empty() || ext->getOperand(0).getType() != sourceType)
    return false;
  auto tensor = ext->getOperand(0).getDefiningOp<bufferization::ToTensorOp>();
  if (!tensor)
    return false;
  Value dst = tensor->getOperand(0);
  auto copy = dyn_cast_or_null<memref::CopyOp>(tensor->getPrevNode());
  if (!copy || !dst.getDefiningOp<memref::AllocOp>())
    return false;
  Value from = copy->getOperand(0), to = copy->getOperand(1);
  if (sliced) {
    auto srcSlice = from.getDefiningOp<memref::SubViewOp>();
    auto dstSlice = to.getDefiningOp<memref::SubViewOp>();
    if (!srcSlice || !dstSlice)
      return false;
    from = srcSlice.getSource();
    to = dstSlice.getSource();
  }
  auto view = from.getDefiningOp<memref::ReinterpretCastOp>();
  return to == dst && view && view.getSource() == arg;
}

inline bool constantFill(Value v, double expected) {
  auto fill = v.getDefiningOp<linalg::FillOp>();
  if (!fill)
    return false;
  auto c = fill->getOperand(0).getDefiningOp<arith::ConstantOp>();
  return c && isa<FloatAttr>(c.getValue()) &&
         cast<FloatAttr>(c.getValue()).getValueAsDouble() == expected;
}

inline bool inverse(Value inv, Value x, Block &entry, bool sliced) {
  auto div = inv.getDefiningOp<arith::DivFOp>();
  if (!strict(div) || !constantFill(div.getLhs(), 1.0))
    return false;
  auto root = div.getRhs().getDefiningOp<math::SqrtOp>();
  if (!strict(root))
    return false;
  auto add = root->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!strict(add))
    return false;
  auto eps = add.getRhs().getDefiningOp<linalg::FillOp>();
  auto mean = add.getLhs().getDefiningOp<arith::DivFOp>();
  if (!eps || eps->getOperand(0) != entry.getArgument(12) || !strict(mean))
    return false;
  auto count = mean.getRhs().getDefiningOp<linalg::FillOp>();
  auto sum = mean.getLhs().getDefiningOp<linalg::ReduceOp>();
  if (!count || !sum || sum->getNumOperands() != 2 ||
      sum.getDimensions() != ArrayRef<int64_t>{1} ||
      !constantFill(sum->getOperand(1), 0.0))
    return false;
  auto width = count->getOperand(0).getDefiningOp<arith::SIToFPOp>();
  auto square = sum->getOperand(0).getDefiningOp<arith::MulFOp>();
  if (!width || width->getOperand(0) != entry.getArgument(11) || !strict(square) ||
      square.getLhs() != square.getRhs())
    return false;
  Block &body = sum->getRegion(0).front();
  auto plus = dyn_cast<arith::AddFOp>(&body.front());
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (body.getNumArguments() != 2 || !strict(plus) || !yield ||
      plus->getNextNode() != yield.getOperation() || yield->getNumOperands() != 1 ||
      yield->getOperand(0) != plus.getResult() ||
      plus.getLhs() != body.getArgument(0) || plus.getRhs() != body.getArgument(1))
    return false;
  if (!sliced)
    return square.getLhs() == x;
  // The prefill mask applies to the sum of squares, not to the first multiply.
  auto pad = square.getLhs().getDefiningOp<tensor::InsertSliceOp>();
  if (!pad || !constantFill(pad.getDest(), 0.0))
    return false;
  auto valid = pad.getSource().getDefiningOp<tensor::ExtractSliceOp>();
  return valid && valid.getSource() == x;
}

inline bool feedsGate(Value scaled, Type outputType) {
  if (!scaled.hasOneUse())
    return false;
  auto out = dyn_cast<arith::MulFOp>(*scaled.getUsers().begin());
  if (!strict(out) || out.getLhs() != scaled || !out->hasOneUse())
    return false;
  auto gate = out.getRhs().getDefiningOp<arith::MulFOp>();
  auto trunc = dyn_cast<arith::TruncFOp>(*out.getResult().getUsers().begin());
  return strict(gate) && gate.getLhs().getDefiningOp<arith::ExtFOp>() &&
         strict(gate.getRhs().getDefiningOp<arith::DivFOp>()) &&
         trunc && trunc.getResult().getType() == outputType;
}

} // namespace gdn_broadcast

inline bool foldGdnBroadcast(ModuleOp module, llvm::StringRef arch) {
  if (arch != "Ascend910B2")
    return false;
  auto fn = module.lookupSymbol<func::FuncOp>("_layer_norm_fwd_1pass_kernel_npu");
  if (!gdn_broadcast::isKernel(module, fn))
    return false;
  Block &entry = fn.getBody().front();
  llvm::SmallVector<linalg::BroadcastOp, 2> ops;
  fn.walk([&](linalg::BroadcastOp op) { ops.push_back(op); });
  if (ops.size() != 2 || ops[0]->getBlock() != &entry)
    return false;
  auto row = ops[0], col = ops[1];
  auto first = dyn_cast_or_null<arith::MulFOp>(row->getNextNode());
  auto second = dyn_cast_or_null<arith::MulFOp>(col->getNextNode());
  if (!gdn_broadcast::strict(first) || !gdn_broadcast::strict(second) ||
      first->getNextNode() != col.getOperation() || !first->hasOneUse())
    return false;
  OpBuilder b(second);
  bool prefill = module->hasAttr("tt.full_row_copy");
  if (prefill && !module->getAttrOfType<UnitAttr>("tt.full_row_copy"))
    return false;
  int64_t rows = prefill ? 64 : 32;
  auto matrix = RankedTensorType::get({rows, 128}, b.getF32Type());
  auto bf16 = RankedTensorType::get({rows, 128}, b.getBF16Type());
  auto invType = RankedTensorType::get({rows}, b.getF32Type());
  auto weightType = RankedTensorType::get({128}, b.getF32Type());
  if (!gdn_broadcast::broadcast(row, 1, invType, matrix) ||
      !gdn_broadcast::broadcast(col, 0, weightType, matrix) ||
      row.getInit() != col.getInit() || first.getRhs() != row->getResult(0) ||
      second.getLhs() != first.getResult() || second.getRhs() != col->getResult(0))
    return false;
  Value x = first.getLhs(), inv = row.getInput(), weight = col.getInput();
  if (!inv.hasOneUse() || !weight.hasOneUse() ||
      !gdn_broadcast::load(x, bf16, entry.getArgument(2), prefill) ||
      !gdn_broadcast::load(weight, RankedTensorType::get({128}, b.getBF16Type()),
                           entry.getArgument(4), prefill) ||
      !gdn_broadcast::inverse(inv, x, entry, prefill) ||
      !gdn_broadcast::feedsGate(second.getResult(), bf16))
    return false;

  // Use the broadcast indexing maps, in the original operand order.
  auto id = b.getMultiDimIdentityMap(2);
  AffineMap maps[] = {id, id.dropResults(row.getDimensions()),
                     id.dropResults(col.getDimensions()), id};
  utils::IteratorType loops[] = {utils::IteratorType::parallel,
                                 utils::IteratorType::parallel};
  auto fused = b.create<linalg::GenericOp>(
      second.getLoc(), TypeRange{matrix}, ValueRange{x, inv, weight},
      ValueRange{col.getInit()}, ArrayRef<AffineMap>(maps),
      ArrayRef<utils::IteratorType>(loops),
      [&](OpBuilder &inner, Location loc, ValueRange args) {
        auto norm = inner.create<arith::MulFOp>(first.getLoc(), args[0], args[1]);
        auto scaled = inner.create<arith::MulFOp>(second.getLoc(), norm.getResult(),
                                                  args[2]);
        inner.create<linalg::YieldOp>(loc, scaled.getResult());
      });
  second.getResult().replaceAllUsesWith(fused->getResult(0));
  second.erase();
  col.erase();
  first.erase();
  row.erase();
  return true;
}

} // namespace mlir::triton

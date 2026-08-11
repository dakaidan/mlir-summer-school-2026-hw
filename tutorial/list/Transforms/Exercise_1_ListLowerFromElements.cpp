//===- Exercise_1_ListLowerFromElements.cpp ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the `list-lower-from-elements` pass.
//
//===----------------------------------------------------------------------===//

#include "list/Transforms/ListPasses.h"

#include "list/IR/List.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace list {

#define GEN_PASS_DEF_LISTLOWERFROMELEMENTS
#include "list/Transforms/ListPasses.h.inc"

namespace {

struct ListLowerFromElementsPass
    : public impl::ListLowerFromElementsBase<ListLowerFromElementsPass> {

  void runOnOperation() override {
      SmallVector<FromElementsOp> ops;
      getOperation()->walk([&](FromElementsOp op) { ops.push_back(op); });

      for (FromElementsOp op : ops) {
        OpBuilder builder(op);
        const Location loc = op.getLoc();
        const Type listType = op.getResult().getType();

        Value current = EmptyOp::create(builder, loc, listType).getResult();
        for (const Value arg : op.getOperands()) {
            current = PushBackOp::create(builder, loc, current, arg).getResult();
        }
        op.replaceAllUsesWith(current);
        op.erase();
      }
  }
};

} // namespace

} // namespace list
} // namespace mlir

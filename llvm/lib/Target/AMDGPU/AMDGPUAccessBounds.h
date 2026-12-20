//===- AMDGPUAccessBounds.h - Bytes a kernel reads and writes ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This pass looks at one GPU kernel at a time.
/// A kernel is a function that the GPU runs once per thread.
///
/// For each pointer argument of the kernel, the pass prints which bytes the
/// kernel reads and which bytes it writes. The bytes are counted from the
/// start of the argument.
///
/// The output has one block per kernel:
///
///   kernel NAME
///   argN OFFSET SIZE MODE
///
/// - OFFSET is the first byte.
/// - SIZE is the number of bytes. It is "?" when the pass does not know it.
/// - MODE is R (read), W (write), RW (read and write) or A (atomic).
///
/// Run it with:
///
///   opt -passes=amdgpu-print-access-bounds -disable-output kernels.ll
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUACCESSBOUNDS_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUACCESSBOUNDS_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class Function;
class raw_ostream;

/// Prints the bytes that each kernel reads and writes.
class AMDGPUAccessBoundsPrinterPass
    : public RequiredPassInfoMixin<AMDGPUAccessBoundsPrinterPass> {
  /// Where the result is printed.
  raw_ostream &OS;

public:
  explicit AMDGPUAccessBoundsPrinterPass(raw_ostream &OS) : OS(OS) {}

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

} // end namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUACCESSBOUNDS_H

//===- AMDGPUAccessBounds.cpp - Bytes a kernel reads and writes -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// AMDGPUAccessBounds.h describes what the pass prints.
///
/// The work is split into six steps. Each step is one function in this file.
///
///   1. collectAccesses       Find the loads and stores of the kernel.
///   2. splitAddress          Write an address as base + offset.
///   3. classifyBase          Find which kernel argument the base is.
///   4. boundOffset           Find the lowest and the highest offset.
///   5. mergeSegments         Join the accesses of one argument.
///   6. segmentFromSignature  Use the notes on the argument.
///
/// When step 4 finds no useful bounds for an access, the access covers its
/// whole argument.
///
/// The pass must never print less than the kernel really touches.
/// So when the body has one access that the pass does not understand,
/// the pass uses step 6 for every argument of that kernel.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUAccessBounds.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdint>
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "amdgpu-access-bounds"

/// When this option is given, the pass also prints one comment line for each
/// memory access. Comment lines start with ";".
static cl::opt<bool> ShowAccesses(
    "amdgpu-access-bounds-show-accesses",
    cl::desc("Also print one comment line for each memory access"),
    cl::init(false), cl::Hidden);

namespace {

/// How the kernel uses some bytes.
enum class AccessMode { Read, Write, ReadWrite, Atomic };

/// One access to memory in the body of a kernel: one load or one store.
struct MemoryAccess {
  Instruction *Inst; ///< The instruction that touches memory.
  Value *Pointer;    ///< The address that it uses.
  uint64_t Bytes;    ///< How many bytes it touches each time it runs.
  AccessMode Mode;
};

/// All accesses of one kernel.
struct KernelAccesses {
  SmallVector<MemoryAccess, 16> Accesses;

  /// False when the kernel has an instruction that touches memory and that
  /// step 1 does not handle yet.
  bool Complete = true;
};

/// An address written as base + offset.
struct AddressParts {
  const SCEV *Base = nullptr;   ///< The start address. Null when unknown.
  const SCEV *Offset = nullptr; ///< The bytes from the base to the access.
};

/// What the base of an address is.
struct BaseInfo {
  enum KindTy {
    Argument,   ///< The start of one kernel argument.
    NotABuffer, ///< Memory that no other kernel can see.
    Unknown     ///< The pass could not tell.
  };
  KindTy Kind = Unknown;
  unsigned ArgNo = 0; ///< Only valid when Kind is Argument.
};

/// The lowest and the highest offset at which an access can start.
struct OffsetBounds {
  uint64_t Lowest;
  uint64_t Highest;
};

/// A run of bytes inside one argument. This is one line of the output.
struct Segment {
  unsigned ArgNo = 0;           ///< Which argument of the kernel.
  uint64_t Offset = 0;          ///< The first byte.
  std::optional<uint64_t> Size; ///< The number of bytes. Empty means unknown.
  AccessMode Mode = AccessMode::ReadWrite;
};

} // end anonymous namespace


/// Finds every instruction of the kernel that reads or writes memory.
static KernelAccesses collectAccesses(Function &F) {
  const DataLayout &DL = F.getDataLayout();
  KernelAccesses Result;

  for (Instruction &I : instructions(F)) {
    if (auto *Load = dyn_cast<LoadInst>(&I)) {
      uint64_t Bytes = DL.getTypeStoreSize(Load->getType()).getFixedValue();
      Result.Accesses.push_back(
          {Load, Load->getPointerOperand(), Bytes, AccessMode::Read});
      continue;
    }

    if (auto *Store = dyn_cast<StoreInst>(&I)) {
      Type *StoredType = Store->getValueOperand()->getType();
      uint64_t Bytes = DL.getTypeStoreSize(StoredType).getFixedValue();
      Result.Accesses.push_back(
          {Store, Store->getPointerOperand(), Bytes, AccessMode::Write});
      continue;
    }

    if (auto *AtomicRMW = dyn_cast<AtomicRMWInst>(&I)) {
      uint64_t Bytes = DL.getTypeStoreSize(AtomicRMW->getValOperand()->getType()).getFixedValue();
      Result.Accesses.push_back(
          {AtomicRMW, AtomicRMW->getPointerOperand(), Bytes, AccessMode::Atomic});
      continue;
    }

    if (auto *CmpXchg = dyn_cast<AtomicCmpXchgInst>(&I)) {
      uint64_t Bytes = DL.getTypeStoreSize(CmpXchg->getNewValOperand()->getType()).getFixedValue();
      Result.Accesses.push_back(
          {CmpXchg, CmpXchg->getPointerOperand(), Bytes, AccessMode::Atomic});
      continue;
    }

    // Any other instruction that touches memory is not handled yet.
    // The pass must not ignore it, so the kernel is marked as not complete.
    if (I.mayReadOrWriteMemory())
      Result.Complete = false;
  }

  return Result;
}

/// the base is %9 and the offset is  4 * (256 * block + thread).
static AddressParts splitAddress(ScalarEvolution &SE, Value *Pointer) {
  const auto *SCEV = SE.getSCEV(Pointer);
  const auto *Base = SE.getPointerBase(SCEV);
  const auto *Offset = SE.getMinusSCEV(SCEV, Base);
  if (isa<SCEVCouldNotCompute>(Offset))
    return AddressParts();
  
  return AddressParts{Base, Offset};
}

static std::optional<unsigned> argumentAtSegmentByte(const Function &F,
                                                     uint64_t Wanted) {
  const DataLayout &DL = F.getDataLayout();
  uint64_t Offset = 0;

  for (const Argument &Arg : F.args()) {
    // A "byref" argument lies in the segment itself, not behind a pointer.
    bool IsByRef = Arg.hasByRefAttr();
    Type *ArgTy = IsByRef ? Arg.getParamByRefType() : Arg.getType();
    MaybeAlign ParamAlign = IsByRef ? Arg.getParamAlign() : std::nullopt;
    Align ABITypeAlign = DL.getValueOrABITypeAlignment(ParamAlign, ArgTy);

    Offset = alignTo(Offset, ABITypeAlign);
    if (Offset == Wanted)
      return Arg.getArgNo();
    Offset += DL.getTypeAllocSize(ArgTy);
  }

  return std::nullopt;
}

static BaseInfo classifyBase(const SCEV *Base, const Function &F) {
  BaseInfo Info; // The kind starts as Unknown.

  const auto *BaseValue = dyn_cast_or_null<SCEVUnknown>(Base);
  if (!BaseValue)
    return Info;
  const Value *V = BaseValue->getValue();
  if (!V->getType()->isPointerTy())
    return Info;
  unsigned AddressSpace = V->getType()->getPointerAddressSpace();

  // No other kernel can see these three kinds of memory:
  //   - shared memory (3): each block of threads has its own copy;
  //   - constant memory (4): the kernel argument segment is there;
  //   - private memory (5): the stack of one thread.
  if (AddressSpace == AMDGPUAS::LOCAL_ADDRESS ||
      AddressSpace == AMDGPUAS::CONSTANT_ADDRESS ||
      AddressSpace == AMDGPUAS::PRIVATE_ADDRESS) {
    Info.Kind = BaseInfo::NotABuffer;
    return Info;
  }
  if (AddressSpace != AMDGPUAS::GLOBAL_ADDRESS)
    return Info;
  const auto *Cast = dyn_cast<AddrSpaceCastInst>(V);
  if (!Cast)
    return Info;
  const Value *Source = Cast->getPointerOperand();

  uint64_t Element = 0;
  if (const auto *IntToPtr = dyn_cast<IntToPtrInst>(Source)) {
    const auto *Extract = dyn_cast<ExtractElementInst>(IntToPtr->getOperand(0));
    if (!Extract || !Extract->getType()->isIntegerTy(64))
      return Info;
    const auto *Index = dyn_cast<ConstantInt>(Extract->getIndexOperand());
    if (!Index)
      return Info;
    Element = Index->getZExtValue();
    Source = Extract->getVectorOperand();
  }

  const auto *Load = dyn_cast<LoadInst>(Source);
  if (!Load)
    return Info;
  const DataLayout &DL = F.getDataLayout();
  const Value *LoadPointer = Load->getPointerOperand();
  APInt LoadOffset(DL.getIndexTypeSizeInBits(LoadPointer->getType()), 0);
  const Value *Segment = LoadPointer->stripAndAccumulateConstantOffsets(
      DL, LoadOffset, /*AllowNonInbounds=*/true);
  const auto *Call = dyn_cast<IntrinsicInst>(Segment);
  if (!Call ||
      Call->getIntrinsicID() != Intrinsic::amdgcn_kernarg_segment_ptr)
    return Info;

  uint64_t ByteInSegment = LoadOffset.getZExtValue() + 8 * Element;
  std::optional<unsigned> ArgNo = argumentAtSegmentByte(F, ByteInSegment);
  if (!ArgNo)
    return Info;

  // The argument must be a plain pointer to a buffer.
  const Argument *Arg = F.getArg(*ArgNo);
  if (!Arg->getType()->isPointerTy() || Arg->hasByRefAttr())
    return Info;

  Info.Kind = BaseInfo::Argument;
  Info.ArgNo = *ArgNo;
  return Info;
}

namespace {

/// Rewrites an offset so that ScalarEvolution can read the 24-bit multiply.
///
/// The AMD backend replaces a multiply of two small numbers with a call:
///
///   %p = call i32 @llvm.amdgcn.mul.u24.i32(i32 %a, i32 %b)
///
/// The call takes the low 24 bits of %a and of %b and multiplies them.
/// ScalarEvolution does not know this call. It sees %p as a value that can be
/// any number. Then the range of the offset is of no use.
///
/// This class replaces %p with  (low 24 bits of %a) * (low 24 bits of %b).
/// That is the same number, and ScalarEvolution can find its range.
class Mul24Rewriter : public SCEVRewriteVisitor<Mul24Rewriter> {
public:
  explicit Mul24Rewriter(ScalarEvolution &SE) : SCEVRewriteVisitor(SE) {}

  /// SCEVUnknown is a value that ScalarEvolution does not look inside.
  const SCEV *visitUnknown(const SCEVUnknown *Expr) {
    const auto *Call = dyn_cast<IntrinsicInst>(Expr->getValue());
    if (!Call || !Call->getType()->isIntegerTy())
      return Expr;

    // mul.u24 reads its operands as numbers without a sign.
    // mul.i24 reads them as numbers with a sign.
    bool IsSigned;
    switch (Call->getIntrinsicID()) {
    case Intrinsic::amdgcn_mul_u24:
      IsSigned = false;
      break;
    case Intrinsic::amdgcn_mul_i24:
      IsSigned = true;
      break;
    default:
      return Expr;
    }

    Type *ResultTy = Call->getType();
    const SCEV *Left = low24Bits(Call->getArgOperand(0), IsSigned, ResultTy);
    const SCEV *Right = low24Bits(Call->getArgOperand(1), IsSigned, ResultTy);
    return SE.getMulExpr(Left, Right);
  }

private:
  /// Returns the low 24 bits of \p Operand, made as wide as \p ResultTy.
  const SCEV *low24Bits(Value *Operand, bool IsSigned, Type *ResultTy) {
    // The operand can hold another 24-bit multiply, so rewrite it too.
    const SCEV *Whole = visit(SE.getSCEV(Operand));
    Type *Int24Ty = IntegerType::get(SE.getContext(), 24);
    const SCEV *Low = SE.getTruncateExpr(Whole, Int24Ty);
    return IsSigned ? SE.getSignExtendExpr(Low, ResultTy)
                    : SE.getZeroExtendExpr(Low, ResultTy);
  }
};

} // end anonymous namespace

/// Finds the lowest and the highest offset at which the access can start.
///
/// \p AccessBytes is the size of one access.
/// \p ArgBytes is the size of the argument. It is 0 when the size is unknown.
///
/// \p Log is null, or the stream that gets the formula of the offset.
///
/// Returns nothing when the bounds are unknown or are of no use. The caller
/// then takes the whole argument.
static std::optional<OffsetBounds> boundOffset(ScalarEvolution &SE,
                                               const SCEV *Offset,
                                               uint64_t AccessBytes,
                                               uint64_t ArgBytes,
                                               raw_ostream *Log) {
  if (!Offset)
    return std::nullopt;

  // Make the 24-bit multiply readable for ScalarEvolution.
  // This changes only the formula. It does not change the kernel.
  Mul24Rewriter Rewriter(SE);
  const SCEV *Original = Offset;
  Offset = Rewriter.visit(Original);

  if (Log) {
    *Log << ";     offset formula: " << *Original << "\n";
    if (Offset != Original)
      *Log << ";     with the 24-bit multiply rule: " << *Offset << "\n";
  }

  ConstantRange Range = SE.getUnsignedRange(Offset);

  if (Range.isFullSet() || Range.isEmptySet() || Range.isWrappedSet())
    return std::nullopt;
  if (Range.getBitWidth() > 64)
    return std::nullopt;

  OffsetBounds Bounds;
  Bounds.Lowest = Range.getUnsignedMin().getZExtValue();
  Bounds.Highest = Range.getUnsignedMax().getZExtValue();

  if (ArgBytes != 0) {
    if (AccessBytes > ArgBytes || Bounds.Highest > ArgBytes - AccessBytes)
      return std::nullopt;
  }

  return Bounds;
}

/// Joins two modes into one.
static AccessMode joinModes(AccessMode A, AccessMode B) {
  if (A == B)
    return A;
  if (A == AccessMode::Atomic || B == AccessMode::Atomic)
    return AccessMode::Atomic;
  return AccessMode::ReadWrite;
}

static std::optional<Segment> mergeSegments(ArrayRef<Segment> Segments,
                                            unsigned ArgNo) {
  // TODO: this is the simplest choice. It also covers bytes between two
  //       segments that the kernel does not touch. The output format allows
  //       several segments for one argument.
  std::optional<Segment> Result;

  for (const Segment &S : Segments) {
    if (S.ArgNo != ArgNo)
      continue;

    if (!Result) {
      Result = S;
      continue;
    }

    uint64_t First = std::min(Result->Offset, S.Offset);
    if (Result->Size && S.Size) {
      uint64_t End =
          std::max(Result->Offset + *Result->Size, S.Offset + *S.Size);
      Result->Size = End - First;
    } else {
      // One size is unknown, so the joined size is unknown.
      Result->Size = std::nullopt;
    }
    Result->Offset = First;
    Result->Mode = joinModes(Result->Mode, S.Mode);
  }

  return Result;
}

//===----------------------------------------------------------------------===//
// Step 6. Use the notes on the argument.
//===----------------------------------------------------------------------===//

/// Builds the segment that covers a whole argument.
static Segment wholeArgument(const Argument &Arg, AccessMode Mode) {
  Segment S;
  S.ArgNo = Arg.getArgNo();
  S.Offset = 0;
  S.Mode = Mode;

  // "dereferenceable(N)" says that N bytes are valid behind the pointer.
  // The kernels that XLA makes never touch more than these N bytes.
  if (uint64_t Bytes = Arg.getDereferenceableBytes())
    S.Size = Bytes;

  return S;
}

static std::optional<Segment> segmentFromSignature(const Argument &Arg) {
  // "readnone" says that the kernel never reads or writes this argument.
  if (Arg.hasAttribute(Attribute::ReadNone))
    return std::nullopt;

  AccessMode Mode = AccessMode::ReadWrite;
  if (Arg.hasAttribute(Attribute::ReadOnly))
    Mode = AccessMode::Read;
  else if (Arg.hasAttribute(Attribute::WriteOnly))
    Mode = AccessMode::Write;
  // TODO: an argument with no note can be atomic. Only the body can tell.

  return wholeArgument(Arg, Mode);
}

//===----------------------------------------------------------------------===//
// The pass.
//===----------------------------------------------------------------------===//

/// Runs steps 1 to 4 on the body of the kernel. Adds one segment to
/// \p Segments for each access to a kernel argument.
///
/// Returns false when the body has an access that the pass does not
/// understand. The caller must then use the signature for every argument.
///
/// \p Log is null, or the stream that gets one comment line for each access.
static bool segmentsFromBody(Function &F, ScalarEvolution &SE,
                             SmallVectorImpl<Segment> &Segments,
                             raw_ostream *Log) {
  KernelAccesses Found = collectAccesses(F);
  bool Understood = Found.Complete;

  if (Log && !Found.Complete)
    *Log << "; step 1 does not handle every memory access of this kernel\n";

  for (const MemoryAccess &Access : Found.Accesses) {
    AddressParts Parts = splitAddress(SE, Access.Pointer);

    BaseInfo Base = classifyBase(Parts.Base, F);

    if (Log) {
      *Log << ";" << *Access.Inst << "\n";
      *Log << ";     base: ";
      if (Base.Kind == BaseInfo::Argument)
        *Log << "argument " << Base.ArgNo << "\n";
      else if (Base.Kind == BaseInfo::NotABuffer)
        *Log << "not a buffer\n";
      else
        *Log << "unknown\n";
    }

    if (Base.Kind == BaseInfo::NotABuffer)
      continue;

    if (Base.Kind == BaseInfo::Unknown) {
      Understood = false;
      continue;
    }

    const Argument &Arg = *F.getArg(Base.ArgNo);
    std::optional<OffsetBounds> Bounds = boundOffset(
        SE, Parts.Offset, Access.Bytes, Arg.getDereferenceableBytes(), Log);

    if (Log) {
      if (Bounds)
        *Log << ";     offset: " << Bounds->Lowest << " .. " << Bounds->Highest
             << "\n";
      else
        *Log << ";     offset: no useful bounds\n";
    }

    // No useful bounds: the access can be anywhere in the argument.
    if (!Bounds) {
      Segments.push_back(wholeArgument(Arg, Access.Mode));
      continue;
    }

    // The access starts between Lowest and Highest, and it is Bytes long.
    Segment S;
    S.ArgNo = Base.ArgNo;
    S.Offset = Bounds->Lowest;
    S.Size = Bounds->Highest - Bounds->Lowest + Access.Bytes;
    S.Mode = Access.Mode;
    Segments.push_back(S);
  }

  return Understood;
}

/// Returns the letters that the output format uses for a mode.
static StringRef modeName(AccessMode Mode) {
  switch (Mode) {
  case AccessMode::Read:
    return "R";
  case AccessMode::Write:
    return "W";
  case AccessMode::ReadWrite:
    return "RW";
  case AccessMode::Atomic:
    return "A";
  }
  llvm_unreachable("unknown access mode");
}

/// Prints one line of the output: argN OFFSET SIZE MODE.
static void printSegment(raw_ostream &OS, const Segment &S) {
  OS << "arg" << S.ArgNo << " " << S.Offset << " ";
  if (S.Size)
    OS << *S.Size;
  else
    OS << "?";
  OS << " " << modeName(S.Mode) << "\n";
}

PreservedAnalyses
AMDGPUAccessBoundsPrinterPass::run(Function &F, FunctionAnalysisManager &AM) {
  // Only kernels are launched on the GPU. Skip every other function.
  if (F.isDeclaration() || F.getCallingConv() != CallingConv::AMDGPU_KERNEL)
    return PreservedAnalyses::all();

  ScalarEvolution &SE = AM.getResult<ScalarEvolutionAnalysis>(F);

  OS << "kernel " << F.getName() << "\n";

  SmallVector<Segment, 8> Segments;
  bool Understood =
      segmentsFromBody(F, SE, Segments, ShowAccesses ? &OS : nullptr);

  for (const Argument &Arg : F.args()) {
    if (!Arg.getType()->isPointerTy())
      continue;

    // Trust the body only when the pass understood every access in it.
    std::optional<Segment> S = Understood
                                   ? mergeSegments(Segments, Arg.getArgNo())
                                   : segmentFromSignature(Arg);
    if (S)
      printSegment(OS, *S);
  }

  // The pass only prints. It does not change the kernel.
  return PreservedAnalyses::all();
}

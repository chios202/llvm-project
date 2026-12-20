; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=amdgpu-print-access-bounds \
; RUN:   -amdgpu-access-bounds-show-accesses -disable-output %s | FileCheck %s

; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes='print<scalar-evolution>' \
; RUN:   -disable-output %s 2>&1 | FileCheck %s --check-prefix=PLAIN

; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=amdgpu-print-access-bounds \
; RUN:   -S %s -o %t.with-pass.ll
; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=no-op-module \
; RUN:   -S %s -o %t.no-pass.ll
; RUN: diff %t.with-pass.ll %t.no-pass.ll

; The rule for the 24-bit multiply in step 4. In the offset formula it
; replaces a call of llvm.amdgcn.mul.u24 or mul.i24 with
; (low 24 bits of %a) * (low 24 bits of %b).
;
; The first RUN prints the formula before and after the rule. PLAIN shows
; that ScalarEvolution alone knows nothing about the call. The diff shows
; that the pass does not change the kernels.

; A plain multiply, to compare with. The rule has nothing to replace.
; CHECK-LABEL: kernel plain_multiply
; CHECK-NEXT: ;  %pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  %value = load float, ptr addrspace(1) %cell
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (12 * (zext i32 %thread to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: 0 .. 3060
; CHECK-NEXT: arg0 0 3064 R
define amdgpu_kernel void @plain_multiply(ptr noalias readonly dereferenceable(3072) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %product = mul nuw nsw i32 %thread, 3
  %product.wide = zext nneg i32 %product to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %product.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

; The same kernel with the 24-bit call. After the rule the formula and the
; bounds are the same as in plain_multiply.
; PLAIN-LABEL: Classifying expressions for: @unsigned_multiply
; PLAIN:      %product = call i32 @llvm.amdgcn.mul.u24.i32(i32 %thread, i32 3)
; PLAIN-NEXT: %product U: full-set S: full-set
; CHECK-LABEL: kernel unsigned_multiply
; CHECK-NEXT: ;  %pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  %value = load float, ptr addrspace(1) %cell
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (4 * (zext i32 %product to i64))<nuw><nsw>
; CHECK-NEXT: ;     with the 24-bit multiply rule: (12 * (zext i32 %thread to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: 0 .. 3060
; CHECK-NEXT: arg0 0 3064 R
define amdgpu_kernel void @unsigned_multiply(ptr noalias readonly dereferenceable(3072) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %product = call i32 @llvm.amdgcn.mul.u24.i32(i32 %thread, i32 3)
  %product.wide = zext nneg i32 %product to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %product.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

; The call with a 64-bit result.
; CHECK-LABEL: kernel wide_result
; CHECK-NEXT: ;  %pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  %value = load float, ptr addrspace(1) %cell
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (4 * %product)<nuw><nsw>
; CHECK-NEXT: ;     with the 24-bit multiply rule: (12 * (zext i32 %thread to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: 0 .. 3060
; CHECK-NEXT: arg0 0 3064 R
define amdgpu_kernel void @wide_result(ptr noalias readonly dereferenceable(3072) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %product = call i64 @llvm.amdgcn.mul.u24.i64(i32 %thread, i32 3)
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %product
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

; One 24-bit multiply uses the result of another one.
; CHECK-LABEL: kernel multiply_in_multiply
; CHECK-NEXT: ;  %pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  %value = load float, ptr addrspace(1) %cell
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (4 * (zext i32 %outer to i64))<nuw><nsw>
; CHECK-NEXT: ;     with the 24-bit multiply rule: (60 * (zext i32 %thread to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: 0 .. 15300
; CHECK-NEXT: arg0 0 15304 R
define amdgpu_kernel void @multiply_in_multiply(ptr noalias readonly dereferenceable(15360) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %inner = call i32 @llvm.amdgcn.mul.u24.i32(i32 %thread, i32 3)
  %outer = call i32 @llvm.amdgcn.mul.u24.i32(i32 %inner, i32 5)
  %outer.wide = zext nneg i32 %outer to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %outer.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

; The multiplied number comes from the buffer. The rule only knows that it
; fits in 24 bits, so the pass takes the whole buffer.
; CHECK-LABEL: kernel operand_from_data
; CHECK-NEXT: ;  %pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  %number = load i32, ptr addrspace(1) %buffer
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: 0
; CHECK-NEXT: ;     offset: 0 .. 0
; CHECK-NEXT: ;  %value = load float, ptr addrspace(1) %cell
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (4 * (zext i32 %product to i64))<nuw><nsw>
; CHECK-NEXT: ;     with the 24-bit multiply rule: (12 * (zext i24 (trunc i32 %number to i24) to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: no useful bounds
; CHECK-NEXT: arg0 0 3072 R
define amdgpu_kernel void @operand_from_data(ptr noalias readonly dereferenceable(3072) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %number = load i32, ptr addrspace(1) %buffer, align 4
  %product = call i32 @llvm.amdgcn.mul.u24.i32(i32 %number, i32 3)
  %product.wide = zext nneg i32 %product to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %product.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

; mul.i24 reads the low 24 bits as a number with a sign.
; CHECK-LABEL: kernel signed_multiply
; CHECK-NEXT: ;  %pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  %value = load float, ptr addrspace(1) %cell
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (4 * (zext i32 %product to i64))<nuw><nsw>
; CHECK-NEXT: ;     with the 24-bit multiply rule: (12 * (zext i32 %thread to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: 0 .. 3060
; CHECK-NEXT: arg0 0 3064 R
define amdgpu_kernel void @signed_multiply(ptr noalias readonly dereferenceable(3072) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %product = call i32 @llvm.amdgcn.mul.i24.i32(i32 %thread, i32 3)
  %product.wide = zext nneg i32 %product to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %product.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

; Two negative numbers. The formula is right, but step 4 finds no bounds.
; TODO: step 4 can also ask for the range with a sign. Then the answer is
; the smaller "arg0 0 3064 R".
; CHECK-LABEL: kernel signed_negative_numbers
; CHECK-NEXT: ;  %pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  %value = load float, ptr addrspace(1) %cell
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (4 * (zext i32 %product to i64))<nuw><nsw>
; CHECK-NEXT: ;     with the 24-bit multiply rule: (zext i32 (3060 + (-12 * %thread)<nsw>)<nsw> to i64)
; CHECK-NEXT: ;     offset: no useful bounds
; CHECK-NEXT: arg0 0 3072 R
define amdgpu_kernel void @signed_negative_numbers(ptr noalias readonly dereferenceable(3072) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %back = sub nsw i32 %thread, 255
  %product = call i32 @llvm.amdgcn.mul.i24.i32(i32 %back, i32 -3)
  %product.wide = zext nneg i32 %product to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %product.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

declare ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.mul.u24.i32(i32, i32)
declare i32 @llvm.amdgcn.mul.i24.i32(i32, i32)
declare i64 @llvm.amdgcn.mul.u24.i64(i32, i32)

; The thread number goes from 0 to 255.
!0 = !{i32 0, i32 256}

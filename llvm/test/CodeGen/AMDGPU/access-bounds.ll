; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=amdgpu-print-access-bounds \
; RUN:   -disable-output %s \
; RUN:   | FileCheck %s --implicit-check-not=arg --implicit-check-not=kernel

; The pass prints which bytes of each kernel argument a kernel reads and
; writes: argN OFFSET SIZE MODE. MODE is R, W, RW or A (atomic).

@scratch = internal addrspace(3) global [256 x float] poison, align 4

; 4 blocks of 256 threads. Each thread writes its own 4 bytes.
; CHECK-LABEL: kernel whole_buffer
; CHECK-NEXT: arg0 0 8 R
; CHECK-NEXT: arg1 0 4096 W
define amdgpu_kernel void @whole_buffer(ptr noalias readonly dereferenceable(8) %in, ptr noalias writeonly dereferenceable(4096) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointers = load <2 x i64>, ptr addrspace(4) %segment, align 16
  %in.number = extractelement <2 x i64> %pointers, i32 0
  %in.pointer = inttoptr i64 %in.number to ptr
  %out.number = extractelement <2 x i64> %pointers, i32 1
  %out.pointer = inttoptr i64 %out.number to ptr
  %in.buffer = addrspacecast ptr %in.pointer to ptr addrspace(1)
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  %block = call i32 @llvm.amdgcn.workgroup.id.x(), !range !0
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !1
  %first = shl nuw nsw i32 %block, 8
  %index = or disjoint i32 %first, %thread
  %index.wide = zext nneg i32 %index to i64
  %pair = load <2 x i32>, ptr addrspace(1) %in.buffer, align 4
  %value = extractelement <2 x i32> %pair, i32 0
  %place = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %out.buffer, i64 %index.wide
  store i32 %value, ptr addrspace(1) %place, align 4
  ret void
}

; 24 blocks. Each block reads 1024 bytes of a larger buffer.
; CHECK-LABEL: kernel part_of_buffer
; CHECK-NEXT: arg0 0 24576 R
; CHECK-NEXT: arg1 0 24576 W
define amdgpu_kernel void @part_of_buffer(ptr noalias readonly dereferenceable(245760) %in, ptr noalias writeonly dereferenceable(24576) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %in.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %out.place = getelementptr inbounds i8, ptr addrspace(4) %segment, i64 8
  %out.pointer = load ptr, ptr addrspace(4) %out.place, align 8
  %in.buffer = addrspacecast ptr %in.pointer to ptr addrspace(1)
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  %block = call i32 @llvm.amdgcn.workgroup.id.x(), !range !2
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !1
  %block.wide = zext nneg i32 %block to i64
  %thread.wide = zext nneg i32 %thread to i64
  %in.row = getelementptr inbounds nuw [1024 x i8], ptr addrspace(1) %in.buffer, i64 %block.wide
  %in.cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %in.row, i64 %thread.wide
  %value = load float, ptr addrspace(1) %in.cell, align 4
  %out.row = getelementptr inbounds nuw [1024 x i8], ptr addrspace(1) %out.buffer, i64 %block.wide
  %out.cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %out.row, i64 %thread.wide
  store float %value, ptr addrspace(1) %out.cell, align 4
  ret void
}

; 4 threads. Thread t reads 4 bytes at byte 12 + 4 * t.
; CHECK-LABEL: kernel starts_inside
; CHECK-NEXT: arg0 12 16 R
define amdgpu_kernel void @starts_inside(ptr noalias readonly dereferenceable(28) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %in.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %in.buffer = addrspacecast ptr %in.pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %index = add nuw nsw i32 %thread, 3
  %index.wide = zext nneg i32 %index to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %in.buffer, i64 %index.wide
  %value = load i32, ptr addrspace(1) %cell, align 4
  ret void
}

; CHECK-LABEL: kernel read_and_write
; CHECK-NEXT: arg0 0 1024 RW
define amdgpu_kernel void @read_and_write(ptr noalias dereferenceable(1024) %data) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !1
  %thread.wide = zext nneg i32 %thread to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %thread.wide
  %old = load i32, ptr addrspace(1) %cell, align 4
  %new = add i32 %old, 1
  store i32 %new, ptr addrspace(1) %cell, align 4
  ret void
}

; CHECK-LABEL: kernel atomic_update
; CHECK-NEXT: arg0 0 4 A
define amdgpu_kernel void @atomic_update(ptr noalias dereferenceable(64) %counter) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %old = atomicrmw add ptr addrspace(1) %buffer, i32 1 seq_cst
  ret void
}

; The pass joins the reads at byte 0 and at byte 100 into one run of bytes.
; CHECK-LABEL: kernel two_places
; CHECK-NEXT: arg0 0 104 R
define amdgpu_kernel void @two_places(ptr noalias readonly dereferenceable(4096) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %near = load i32, ptr addrspace(1) %buffer, align 4
  %far.place = getelementptr inbounds nuw i8, ptr addrspace(1) %buffer, i64 100
  %far = load i32, ptr addrspace(1) %far.place, align 4
  ret void
}

; 256 threads. Thread t reads 4 bytes at byte 4 * (6 * t).
; CHECK-LABEL: kernel multiply_24_bit
; CHECK-NEXT: arg0 0 6124 R
define amdgpu_kernel void @multiply_24_bit(ptr noalias readonly dereferenceable(8192) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !1
  %index = call i32 @llvm.amdgcn.mul.u24.i32(i32 %thread, i32 6)
  %index.wide = zext nneg i32 %index to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %index.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  ret void
}

; The index comes from data, but the kernel forces it into 0 to 9.
; CHECK-LABEL: kernel clamped_index
; CHECK-NEXT: arg0 0 4 R
; CHECK-NEXT: arg1 0 40 W
define amdgpu_kernel void @clamped_index(ptr noalias readonly dereferenceable(4) %where, ptr noalias writeonly dereferenceable(4096) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %where.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %out.place = getelementptr inbounds i8, ptr addrspace(4) %segment, i64 8
  %out.pointer = load ptr, ptr addrspace(4) %out.place, align 8
  %where.buffer = addrspacecast ptr %where.pointer to ptr addrspace(1)
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  %raw = load i32, ptr addrspace(1) %where.buffer, align 4
  %not.negative = call i32 @llvm.smax.i32(i32 %raw, i32 0)
  %index = call i32 @llvm.umin.i32(i32 %not.negative, i32 9)
  %index.wide = zext nneg i32 %index to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %out.buffer, i64 %index.wide
  store float 1.000000e+00, ptr addrspace(1) %cell, align 4
  ret void
}

; The pass prints nothing for shared memory (address space 3).
; CHECK-LABEL: kernel shared_memory
; CHECK-NEXT: arg0 0 1024 R
define amdgpu_kernel void @shared_memory(ptr noalias readonly dereferenceable(1024) %in) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %pointer = load ptr, ptr addrspace(4) %segment, align 16
  %buffer = addrspacecast ptr %pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !1
  %thread.wide = zext nneg i32 %thread to i64
  %cell = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %buffer, i64 %thread.wide
  %value = load float, ptr addrspace(1) %cell, align 4
  %shared = getelementptr inbounds nuw [4 x i8], ptr addrspace(3) @scratch, i32 %thread
  store float %value, ptr addrspace(3) %shared, align 4
  %back = load float, ptr addrspace(3) %shared, align 4
  ret void
}

; The kernel never touches argument 0, so it gets no line.
; CHECK-LABEL: kernel unused_buffer
; CHECK-NEXT: arg1 0 4 W
define amdgpu_kernel void @unused_buffer(ptr noalias dereferenceable(64) %unused, ptr noalias writeonly dereferenceable(4) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %out.place = getelementptr inbounds i8, ptr addrspace(4) %segment, i64 8
  %out.pointer = load ptr, ptr addrspace(4) %out.place, align 8
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  store i32 0, ptr addrspace(1) %out.buffer, align 4
  ret void
}

; Not a kernel: the pass prints nothing for it.
define void @not_a_kernel(ptr addrspace(1) %buffer) {
  store i32 0, ptr addrspace(1) %buffer, align 4
  ret void
}

declare ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.mul.u24.i32(i32, i32)
declare i32 @llvm.smax.i32(i32, i32)
declare i32 @llvm.umin.i32(i32, i32)

; Ranges of the block and thread numbers: lowest, one past the highest.
!0 = !{i32 0, i32 4}
!1 = !{i32 0, i32 256}
!2 = !{i32 0, i32 24}

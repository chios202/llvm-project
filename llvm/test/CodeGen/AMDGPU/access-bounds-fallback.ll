; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=amdgpu-print-access-bounds \
; RUN:   -disable-output %s \
; RUN:   | FileCheck %s --implicit-check-not=arg --implicit-check-not=kernel

; When the pass cannot find the exact bytes, it prints too many bytes, never
; too few: the whole buffer, or the answer from the notes in the signature.

; The index comes from data, so the pass prints the whole buffer.
; CHECK-LABEL: kernel offset_from_data
; CHECK-NEXT: arg0 0 4 R
; CHECK-NEXT: arg1 0 4096 W
define amdgpu_kernel void @offset_from_data(ptr noalias readonly dereferenceable(4) %where, ptr noalias writeonly dereferenceable(4096) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %where.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %out.place = getelementptr inbounds i8, ptr addrspace(4) %segment, i64 8
  %out.pointer = load ptr, ptr addrspace(4) %out.place, align 8
  %where.buffer = addrspacecast ptr %where.pointer to ptr addrspace(1)
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  %index = load i32, ptr addrspace(1) %where.buffer, align 4
  %index.wide = zext i32 %index to i64
  %cell = getelementptr inbounds [4 x i8], ptr addrspace(1) %out.buffer, i64 %index.wide
  store float 1.000000e+00, ptr addrspace(1) %cell, align 4
  ret void
}

; The base is a select, so the answer comes from the signature:
; no note gives RW, readonly gives R, readnone gives no line.
; CHECK-LABEL: kernel base_is_a_choice
; CHECK-NEXT: arg0 0 64 RW
; CHECK-NEXT: arg1 0 64 RW
; CHECK-NEXT: arg3 0 16 R
define amdgpu_kernel void @base_is_a_choice(ptr dereferenceable(64) %a, ptr dereferenceable(64) %b, ptr readnone dereferenceable(32) %never, ptr readonly dereferenceable(16) %table) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %a.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %b.place = getelementptr inbounds i8, ptr addrspace(4) %segment, i64 8
  %b.pointer = load ptr, ptr addrspace(4) %b.place, align 8
  %a.buffer = addrspacecast ptr %a.pointer to ptr addrspace(1)
  %b.buffer = addrspacecast ptr %b.pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %is.first = icmp eq i32 %thread, 0
  %picked = select i1 %is.first, ptr addrspace(1) %a.buffer, ptr addrspace(1) %b.buffer
  store i32 1, ptr addrspace(1) %picked, align 4
  ret void
}

; The pass does not look inside the called function.
; CHECK-LABEL: kernel calls_a_helper
; CHECK-NEXT: arg0 0 128 W
define amdgpu_kernel void @calls_a_helper(ptr writeonly dereferenceable(128) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %out.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  call void @helper(ptr addrspace(1) %out.buffer)
  ret void
}

; No note in the signature: the mode is RW and the size is "?".
; CHECK-LABEL: kernel size_not_known
; CHECK-NEXT: arg0 0 ? RW
define amdgpu_kernel void @size_not_known(ptr %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %out.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  call void @helper(ptr addrspace(1) %out.buffer)
  ret void
}

declare void @helper(ptr addrspace(1))
declare ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
declare i32 @llvm.amdgcn.workitem.id.x()

; The thread number goes from 0 to 255.
!0 = !{i32 0, i32 256}

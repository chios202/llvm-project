; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=amdgpu-print-access-bounds \
; RUN:   -amdgpu-access-bounds-show-accesses -disable-output %s | FileCheck %s

; With this option the pass also prints, for each access, the instruction,
; its base, its offset formula and the bounds of the offset.

; The first access is the load of the pointer itself: "not a buffer".
; CHECK-LABEL: kernel one_store
; CHECK-NEXT: ;  %out.pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: ;  store i32 7, ptr addrspace(1) %place
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: (4 * (zext i32 %thread to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: 0 .. 1020
; CHECK-NEXT: arg0 0 1024 W
define amdgpu_kernel void @one_store(ptr noalias writeonly dereferenceable(1024) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %out.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  %thread = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %thread.wide = zext nneg i32 %thread to i64
  %place = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %out.buffer, i64 %thread.wide
  store i32 7, ptr addrspace(1) %place, align 4
  ret void
}

; The index comes from data: no bounds, so the whole buffer.
; CHECK-LABEL: kernel index_from_data
; CHECK:      ;  %index = load i32, ptr addrspace(1) %where.buffer
; CHECK-NEXT: ;     base: argument 0
; CHECK-NEXT: ;     offset formula: 0
; CHECK-NEXT: ;     offset: 0 .. 0
; CHECK-NEXT: ;  store i32 7, ptr addrspace(1) %place
; CHECK-NEXT: ;     base: argument 1
; CHECK-NEXT: ;     offset formula: (4 * (zext i32 %index to i64))<nuw><nsw>
; CHECK-NEXT: ;     offset: no useful bounds
; CHECK-NEXT: arg0 0 4 R
; CHECK-NEXT: arg1 0 4096 W
define amdgpu_kernel void @index_from_data(ptr noalias readonly dereferenceable(4) %where, ptr noalias writeonly dereferenceable(4096) %out) {
  %segment = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %where.pointer = load ptr, ptr addrspace(4) %segment, align 16
  %out.place = getelementptr inbounds i8, ptr addrspace(4) %segment, i64 8
  %out.pointer = load ptr, ptr addrspace(4) %out.place, align 8
  %where.buffer = addrspacecast ptr %where.pointer to ptr addrspace(1)
  %out.buffer = addrspacecast ptr %out.pointer to ptr addrspace(1)
  %index = load i32, ptr addrspace(1) %where.buffer, align 4
  %index.wide = zext i32 %index to i64
  %place = getelementptr inbounds [4 x i8], ptr addrspace(1) %out.buffer, i64 %index.wide
  store i32 7, ptr addrspace(1) %place, align 4
  ret void
}

; Step 1 does not handle the call. The log says so in its first line.
; CHECK-LABEL: kernel with_a_helper
; CHECK-NEXT: ; step 1 does not handle every memory access of this kernel
; CHECK-NEXT: ;  %out.pointer = load ptr, ptr addrspace(4) %segment
; CHECK-NEXT: ;     base: not a buffer
; CHECK-NEXT: arg0 0 128 W
define amdgpu_kernel void @with_a_helper(ptr writeonly dereferenceable(128) %out) {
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

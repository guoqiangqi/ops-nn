/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// inplace_apply_adam_with_amsgrad_package/op_kernel/inplace_apply_adam_with_amsgrad_apt.cpp
// =============================================================================
//
// ROLE: Ascend C kernel entry point for InplaceApplyAdamWithAmsgrad.
//   Interface stub aligned with docs/InplaceApplyAdamWithAmsgrad/develop/proto.md
//   §3 (kernel 函数签名):
//
//   template<int RANK>
//   __global__ __aicore__ void inplace_apply_adam_with_amsgrad(
//       GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR vhat,
//       GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr,
//       GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad,
//       GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out, GM_ADDR vhat_out,
//       GM_ADDR workspace, GM_ADDR tiling)
//
//   Parameter order = inputs (OpDef declaration order) -> outputs (OpDef
//   declaration order) -> workspace -> tiling. Parameter names match the
//   OpDef Input/Output names so the build system derives DTYPE_<NAME> macros.
//
//   def-driven dtype (customer requirement 2): the OpDef DataType rows drive
//   kernel binary generation — this entry is compiled once per proto.md §2
//   row (row 1 all-fp32 / row 2 all-fp16 / row 3 all-BF16, the BF16 row
//   added by the 2026-08-08 customer requirement change), each compile
//   injecting DTYPE_VAR = float / half / bfloat16_t; within each binary the
//   RANK=4/8 template instances form the two sub-kernels.
//
//   The function body is a compilable interface stub WITHOUT compute logic:
//   it keeps the framework boilerplate (REGISTER_NONE_TILING, task type,
//   GET_TILING_DATA_WITH_STRUCT tiling-struct binding for both RANK
//   specializations). The real compute chain (VF update of m/v/vhat/var) is
//   implemented by the kernel-developer phase.
//
//   The original sample compute dispatch of the copied project is preserved
//   below inside the function body as `// [REF_SAMPLE]` comments.
//
// CONTENTS:
//   - TilingData4 / TilingData8 aliases (provided by the TilingData header,
//     DESIGN §7: two RANK tiers of InplaceApplyAdamWithAmsgradTilingData<RANK>)
//   - template<int RANK> __global__ void inplace_apply_adam_with_amsgrad(...)
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — InplaceApplyAdamWithAmsgradTilingData
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename, kernel function name
//   UPPER_SNAKE  : INPLACE_APPLY_ADAM_WITH_AMSGRAD  — TPL key macros (arch35 struct header)
//
// =============================================================================

#include "kernel_operator.h" // Ascend C kernel framework (AscendC:: namespace)
// [REF_SAMPLE] the copied sample project instantiated its compute kernel class here:
// [REF_SAMPLE] #include "./inplace_apply_adam_with_amsgrad_kernel.h"   // sample Kernel<T, RANK> class (kept untouched
// in this project)
#include "./inplace_apply_adam_with_amsgrad_kernel.h" // InplaceApplyAdamWithAmsgradKernel<T, RANK> (DESIGN §10/§11; Task 29 Branch-0)
#include "./inplace_apply_adam_with_amsgrad_tiling_data.h" // InplaceApplyAdamWithAmsgradTilingData<RANK> struct + TilingData4/TilingData8 aliases (DESIGN §7)
#include "./inplace_apply_adam_with_amsgrad_struct.h" // ASCENDC_TPL_ARGS_DECL/SEL: RANK template dispatch (tiling keys)

// The two RANK-tier tiling data aliases (DESIGN §7) are provided by the
// TilingData header above:
//   TilingData4 = InplaceApplyAdamWithAmsgradTilingData<4> (effective rank <= 4, tiling key RANK_4)
//   TilingData8 = InplaceApplyAdamWithAmsgradTilingData<8> (effective rank 5-8, tiling key RANK_8)

// ---------------------------------------------------------------------------
// Compile-time dtype instantiation entry (def-driven dtype, DESIGN §10
// "Kernel 入口" point 3): the framework injects DTYPE_VAR per OpDef
// dtype-combination row (naming rule = DTYPE_ + input-0 name uppercased;
// var is the primary state tensor and all 11 inputs share one dtype):
//   proto.md §2 row 1 (all-fp32) -> DTYPE_VAR = float
//   proto.md §2 row 2 (all-fp16) -> DTYPE_VAR = half
//   proto.md §2 row 3 (all-BF16) -> DTYPE_VAR = bfloat16_t
//     (row 3 = bf16 tier, added by the 2026-08-08 customer requirement
//      change, aligning with TF ResourceApplyAdamWithAmsgrad's bfloat16)
// The kernel class below is instantiated as InplaceApplyAdamWithAmsgradKernel<
// DTYPE_VAR, RANK> — each dtype row x RANK{4,8} yields one sub-kernel binary
// (3 dtype rows x 2 RANK tiers = 6 binaries total, DESIGN §6 table 3).
// Task 29 (Branch-0) implements the RANK=4 tier compute chain; the bf16 tier
// follows the updated DESIGN §11 / DESIGN-BRANCH-0 §5 SDK support paths
// (VF1/VF2 scalar multiply via Reg::Duplicate+Reg::Mul; VF4 Sqrt/Div via the
// register-domain bf16->fp32 Cast sub-chain with CAST_RINT round-back).
// Task 36 (Branch-1) wires up the RANK=8 tier — the kernel class is shared
// (template<T, RANK>); RANK=8 triggers the NDDMA outer-loop staging path in
// CopyInBrc (DESIGN §10 CopyInBrc else 分支) when RANK-k > 5; VF1..VF4,
// sync chain, in-place CopyOut, and bf16 paths are all reused.
// ---------------------------------------------------------------------------

// ===========================================================================
// __global__ __aicore__ void inplace_apply_adam_with_amsgrad(...)
//
// Kernel entry (proto.md §3 signature). Each AIV core executes this once.
//
// Template parameter: RANK (4 or 8) — selected by the tiling key at runtime.
//
// Parameters (all GM_ADDR = global memory pointers on device):
//   var, m, v, vhat            — Adam state tensors (var/m/v/vhat/grad share one shape)
//   beta1_power, beta2_power,  — scalar hyper-parameter tensors
//   lr, beta1, beta2, epsilon    (rank-0 or [1]; kernel takes first element)
//   grad                       — gradient tensor
//   var_out, m_out, v_out, vhat_out — in-place aliases of the same-name inputs
//   workspace                  — workspace buffer (16MB system reservation,
//                                unused by the kernel for compute, DESIGN §8/§11)
//   tiling                     — tiling data buffer (InplaceApplyAdamWithAmsgradTilingData<RANK>)
//
// Body: RANK=4 tier runs the full Branch-0 compute chain (Task 29); the
// RANK=8 tier runs the full Branch-1 compute chain (Task 36) — the kernel
// class is shared, RANK=8 triggers the NDDMA outer-loop staging path.
// ===========================================================================
template <int RANK>
__global__ __aicore__ void inplace_apply_adam_with_amsgrad(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR vhat,
                                                           GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr,
                                                           GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad,
                                                           GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                                                           GM_ADDR vhat_out, GM_ADDR workspace, GM_ADDR tiling)
{
    // [REF_SAMPLE] ---- original sample compute dispatch (kept for reference) ----
    // [REF_SAMPLE] // Bundle input pointers into an array for the kernel.
    // [REF_SAMPLE] // Index: 0=x, 1=scale, 2=bias (may be null/unused if has_bias==0)
    // [REF_SAMPLE] GM_ADDR ins[3]   = {x, scale_in, bias};
    // [REF_SAMPLE] // Bundle output pointers: index 0=y
    // [REF_SAMPLE] GM_ADDR outs[1]  = {y};
    // [REF_SAMPLE] ...
    // [REF_SAMPLE] // Compile-time dispatch based on RANK template parameter:
    // [REF_SAMPLE] if constexpr (RANK == 4) {
    // [REF_SAMPLE]     GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
    // [REF_SAMPLE]     InplaceApplyAdamWithAmsgradKernel<DTYPE_X, 4> kernel;
    // [REF_SAMPLE]     kernel.Init(ins, outs, &td);
    // [REF_SAMPLE]     kernel.Process();
    // [REF_SAMPLE] } else {
    // [REF_SAMPLE]     GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
    // [REF_SAMPLE]     InplaceApplyAdamWithAmsgradKernel<DTYPE_X, 8> kernel;
    // [REF_SAMPLE]     kernel.Init(ins, outs, &td);
    // [REF_SAMPLE]     kernel.Process();
    // [REF_SAMPLE] }
    // [REF_SAMPLE] ---- end of original sample compute dispatch ----

    // REGISTER_NONE_TILING: Registers the kernel with the AICore runtime.
    // Tiling data is read manually via GET_TILING_DATA_WITH_STRUCT below.
    REGISTER_NONE_TILING;

    // KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY):
    //   Sets this kernel to run on AIV (AI Vector) cores only.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (RANK == 4) {
        // Branch-0 (tilingKey=0, DESIGN §8): effective rank <= 4. Full
        // compute chain implemented (Task 29).
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        // Input slot order = OpDef declaration order (DESIGN §2.1):
        //   0=var, 1=m, 2=v, 3=vhat, 4=beta1_power, 5=beta2_power, 6=lr,
        //   7=beta1, 8=beta2, 9=epsilon, 10=grad
        GM_ADDR ins[MAX_INPUT_SLOTS] = {var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad};
        // Output slot order = OpDef declaration order; the in-place outputs
        // alias the same-name inputs' GM addresses at runtime (DESIGN §2.5).
        GM_ADDR outs[MAX_OUTPUT_SLOTS] = {var_out, m_out, v_out, vhat_out};
        InplaceApplyAdamWithAmsgradKernel<DTYPE_VAR, 4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        // Branch-1 (tilingKey=1, DESIGN §8): effective rank 5-8. Full
        // compute chain (Task 36). The kernel class is shared with Branch-0
        // (template<T, RANK>); RANK=8 triggers the NDDMA outer-loop staging
        // path in CopyInBrc (DESIGN §10 CopyInBrc else 分支) when RANK-k > 5
        // (k ≤ 2); VF1..VF4 compute chain, sync chain, in-place CopyOut, and
        // bf16 SDK support paths are all reused from Branch-0 (same template).
        // numCores safety net (Task 34): host guarantees numCores >= 1 and
        // SetBlockDim(numCores) != 0; kernel GetCoreRange trusts host values.
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        // Input slot order = OpDef declaration order (same as Branch-0):
        //   0=var, 1=m, 2=v, 3=vhat, 4=beta1_power, 5=beta2_power, 6=lr,
        //   7=beta1, 8=beta2, 9=epsilon, 10=grad
        GM_ADDR ins[MAX_INPUT_SLOTS] = {var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad};
        // Output slot order = OpDef declaration order; the in-place outputs
        // alias the same-name inputs' GM addresses at runtime (DESIGN §2.5).
        GM_ADDR outs[MAX_OUTPUT_SLOTS] = {var_out, m_out, v_out, vhat_out};
        InplaceApplyAdamWithAmsgradKernel<DTYPE_VAR, 8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }

    (void)workspace; // 16MB system reservation; kernel does not compute with it (DESIGN §8)
}

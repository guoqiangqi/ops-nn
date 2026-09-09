/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * thnn_fused_gru_cell_package/op_kernel/thnn_fused_gru_cell_apt.cpp
 * =============================================================================
 * Role: Ascend C kernel entry point for ThnnFusedGruCell on arch35 (Ascend 950).
 *        Contains the __global__ kernel function that runs on the NPU.
 *
 *        The kernel entry signature below is kept consistent with
 *        docs/thnn_fused_gru_cell/develop/proto.md §3 (kernel 函数签名):
 *          template<int RANK>
 *          __global__ __aicore__ void thnn_fused_gru_cell(
 *              GM_ADDR input_gates, GM_ADDR hidden_gates, GM_ADDR hx,
 *              GM_ADDR input_bias, GM_ADDR hidden_bias,
 *              GM_ADDR hy, GM_ADDR storage,
 *              GM_ADDR workspaceGM, GM_ADDR tiling)
 *
 *        Branch-0 implementation (DESIGN.md §10.1): deserialises the
 *        TilingData via GET_TILING_DATA_WITH_STRUCT and drives
 *        ThnnFusedGruCellKernel<DTYPE_INPUT_GATES, RANK>::Init/Process (the
 *        six-phase gate chain R → HN → RHN → N → Z → HY with per-phase
 *        storage early stores, DESIGN-BRANCH-0.md §5).  Parameter order
 *        follows the CANN convention [inputs..., outputs..., framework
 *        workspace, tiling]; the optional bias GM_ADDRs are always passed in
 *        full (null pointer = default ≡ all-zero, presence expressed by
 *        TilingData.biasFlags, proto.md §3).
 *
 * TilingData consumption (DESIGN.md §7 / §6.1, Broadcast 范式
 * broadcast-kernel-entrance.md §1):
 *   - TilingData is RANK-templated: ThnnFusedGruCellTilingData<RANK>; only the
 *     RANK=4 tier is instantiated (tilingKey=0).
 *   - Cross-compiler cannot handle `<>` inside macros — pass the type via a
 *     `using TilingData4 = ThnnFusedGruCellTilingData<4>;` alias.
 *   - Multi-TilingData (per-RANK struct) scenario mandates REGISTER_NONE_TILING,
 *     written BEFORE GET_TILING_DATA_WITH_STRUCT.
 *
 * Contents:
 *   - thnn_fused_gru_cell: the global AICore kernel entry point.  Deserialises
 *     tiling data via GET_TILING_DATA_WITH_STRUCT(TilingData4, ...) and drives
 *     ThnnFusedGruCellKernel<DTYPE_INPUT_GATES, 4>::Init/Process (DESIGN §10.1).
 *   - [REF_SAMPLE] block: the original sample kernel entry logic (Add-custom
 *     style x+y=z pipeline) preserved verbatim in comments.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell  ← device kernel symbol name
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

#include "kernel_operator.h"
#include "arch35/thnn_fused_gru_cell_kernel.h"
#include "arch35/thnn_fused_gru_cell_struct.h"
#include "arch35/thnn_fused_gru_cell_tiling_struct.h"

// 交叉编译器不能在宏里处理 <>（模板尖括号被误解析为比较运算符），
// TilingData 按 RANK 模板化（DESIGN §7），经 using 别名传入宏（范式
// broadcast-kernel-entrance.md §1）。本算子仅实例化 RANK=4 档（§6.1）。
using TilingData4 = ThnnFusedGruCellTilingData<THNN_FUSED_GRU_CELL_RANK_4>;

// [REF_SAMPLE] BEGIN — original sample kernel entry (Add-custom style x+y=z).
// Preserved verbatim as comments; superseded by the prototype-consistent
// template entry below (proto.md §3).  Do not delete.
//
// extern "C" __global__ __aicore__ void thnn_fused_gru_cell(
//     __gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
// {
//     AscendC::InitSocState();
//
//     REGISTER_TILING_DEFAULT(ThnnFusedGruCellTilingData);
//
//     GET_TILING_DATA(tilingData, tiling);
//
//     KernelThnnFusedGruCell<DTYPE_X> op;
//
//     op.Init(x, y, z, tilingData.totalLength, tilingData.blockLength, tilingData.tileLength);
//
//     op.Process();
//
//     AscendC::PipeBarrier<PIPE_ALL>();
// }
//
// [REF_SAMPLE] END

/**
 * thnn_fused_gru_cell: the global AICore kernel entry point (Branch-0
 * implementation, DESIGN.md §10.1).
 *
 * Template parameter:
 *   RANK — instantiated by the ASCENDC_TPL_SEL declaration in
 *   arch35/thnn_fused_gru_cell_struct.h (only RANK_4 → tilingKey=0).
 *
 * Parameters (all GM_ADDR = device global memory pointers, proto.md §3):
 *   input_gates  — (B, 3H) gate matrix from the input-side matmul; dtype anchor.
 *   hidden_gates — (B, 3H) gate matrix from the hidden-side matmul.
 *   hx           — (B, H) previous hidden state; output allocation anchor.
 *   input_bias   — (3H,) optional bias; aclnn null pointer = default (≡ zero);
 *                  presence expressed by TilingData.biasFlags (Init binds the
 *                  GM slot only when the flag bit is set, DESIGN §10.4).
 *   hidden_bias  — (3H,) optional bias; aclnn null pointer = default (≡ zero).
 *   hy           — (B, H) output: new hidden state.
 *   storage    — (B, 5H) output: reverse intermediates, five-segment layout
 *                [rg|zg|ng|hx|gh_n+b2_n], early-stored per phase (§10.5).
 *   workspaceGM  — framework GM workspace (host-side ws[0]=0; unused here;
 *                  named workspaceGM to avoid shadowing the output `storage`).
 *   tiling       — tiling data buffer (ThnnFusedGruCellTilingData<RANK>).
 *
 * Empty-tensor defense (DESIGN §9.7/§10.3): totalTiles=0 → GetCoreRange yields
 * the empty [0,0) interval inside Process and the loop body never executes;
 * PipeBarrier<PIPE_ALL> still drains before exit.
 */
template <int RANK>
__global__ __aicore__ void thnn_fused_gru_cell(GM_ADDR input_gates, GM_ADDR hidden_gates, GM_ADDR hx,
                                               GM_ADDR input_bias, GM_ADDR hidden_bias, GM_ADDR hy, GM_ADDR storage,
                                               GM_ADDR workspaceGM, GM_ADDR tiling)
{
    AscendC::InitSocState();

    // 5 inputs / 2 outputs bundled for the kernel class Init (§10.1); the
    // optional bias GM_ADDRs are always passed in full — the null-pointer
    // slots are skipped inside Init per TilingData.biasFlags (§7.2/§10.4).
    GM_ADDR ins[MAX_INPUT_SLOTS] = {input_gates, hidden_gates, hx, input_bias, hidden_bias};
    GM_ADDR outs[MAX_OUTPUT_SLOTS] = {hy, storage};

    // TilingData 按 RANK 模板化（每档结构体大小不同）：REGISTER_NONE_TILING
    // 声明无默认 tiling struct（custom tiling 路径，范式多 TilingData 场景
    // 的固定写法），必须写在 GET_TILING_DATA_WITH_STRUCT 之前。
    REGISTER_NONE_TILING;

    // Pure vector operator: AIV (AI Vector) cores only.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (RANK == THNN_FUSED_GRU_CELL_RANK_4) {
        // Deserialise the tiling data buffer into the typed struct (RANK_4
        // 档，tilingKey=0).  宏参数经 using 别名 TilingData4 传入（无尖括号）。
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);

        // dtype 锚点 = 首个输入 input_gates（def 驱动，§2.2）：bf16/fp16 实例
        // NEED_CAST=true 走 fp32 计算域，fp32 实例直算（§10.2/§10.5）。
        ThnnFusedGruCellKernel<DTYPE_INPUT_GATES, THNN_FUSED_GRU_CELL_RANK_4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        // RANK_8 档为设计性空位（DESIGN §6.1）：ASCENDC_TPL_SEL 仅选 RANK_4，
        // tilingKey=1 不实例化，构建系统不会实例化本分支（模板形状保留）。
        using TilingData8 = ThnnFusedGruCellTilingData<THNN_FUSED_GRU_CELL_RANK_8>;
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        ThnnFusedGruCellKernel<DTYPE_INPUT_GATES, THNN_FUSED_GRU_CELL_RANK_8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
}

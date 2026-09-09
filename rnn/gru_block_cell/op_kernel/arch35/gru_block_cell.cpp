/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// rnn/gru_block_cell/op_kernel/arch35/gru_block_cell.cpp
// =============================================================================
//
// ROLE: Ascend C kernel entry point for GruBlockCell（MIX 1 AIC : 2 AIV）.
//   核函数签名与 proto 契约一致：template <uint32_t dtype> + 10 个 GM_ADDR
//   张量入参（6 入 4 出，顺序与 OpDef 注册一致）+ workspace + tiling。
//
// 实现要点：
//   - KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)：MIX 任务类型（算子框架
//     会对入口改名，__mix__(1,2) 属性形式会被直接拒绝；宏形式承载 1 AIC : 2 AIV
//     的固有配比，DESIGN §10.1 编译宏注释）；
//   - 空判提前返回：B/I/H ≤ 0 或超 2^31−1 上界时直接返回（host tiling gate 已
//     保证合法域，kernel 侧防御性复检——下界对应 DESIGN §2.4 空 tensor 拒绝，
//     上界防线防 int64→uint32 窄化回绕）；
//   - GET_TILING_DATA_WITH_STRUCT 反序列化 host TilingFunc 填写的
//     GruBlockCellTilingData；
//   - GruBlockCellKernel<float> Init/Process：真实计算链（arch35/
//     gru_block_cell_kernel.h，DESIGN §10 / DESIGN-BRANCH-0 §3–§5）。
//
// CONTENTS:
//   - template <uint32_t dtype> __global__ __aicore__ void gru_block_cell(...)
//     —— Kernel Entry（对齐 proto / DESIGN §10.1）
//
// KEY MACROS AND CONVENTIONS:
//   __global__ __aicore__  — Ascend C attribute for NPU kernel functions
//   GM_ADDR                — global memory address type (pointer to device DRAM)
//   REGISTER_TILING_DEFAULT — registers the default tiling struct with runtime
//   KERNEL_TASK_TYPE_DEFAULT — sets the task type for this kernel (MIX 1:2)
//   GET_TILING_DATA_WITH_STRUCT(StructType, varName, tilingAddr) — deserializes
//     tiling data from the tiling buffer into the struct（TilingData 结构体注册）
//   AscendC::InitSocState() — SoC 状态初始化（MIX 跨核通信前置，950 必调）
// =============================================================================

#include "kernel_operator.h"              // Ascend C kernel framework (AscendC:: namespace)
#include "gru_block_cell_tiling_struct.h" // GruBlockCellTilingData（DESIGN §7 汇总结构体）
#include "gru_block_cell_struct.h"        // GRU_BLOCK_CELL_TPL_FP32（DESIGN §6 TPL，单档 key=0）
#include "gru_block_cell_kernel.h"        // GruBlockCellKernel（DESIGN §10 MIX 实现）

// ===========================================================================
// Kernel Entry — 签名对齐 proto / DESIGN §10.1：
//   template <uint32_t dtype>
//   __global__ __aicore__ void gru_block_cell(GM_ADDR x, GM_ADDR hPrev,
//       GM_ADDR wRu, GM_ADDR wC, GM_ADDR bRu, GM_ADDR bC,
//       GM_ADDR r, GM_ADDR u, GM_ADDR c, GM_ADDR h,
//       GM_ADDR workspace, GM_ADDR tiling)
// ===========================================================================
template <uint32_t dtype>
__global__ __aicore__ void gru_block_cell(GM_ADDR x, GM_ADDR hPrev, GM_ADDR wRu, GM_ADDR wC, GM_ADDR bRu, GM_ADDR bC,
                                          GM_ADDR r, GM_ADDR u, GM_ADDR c, GM_ADDR h, GM_ADDR workspace, GM_ADDR tiling)
{
    // REGISTER_TILING_DEFAULT: 向运行时注册默认 TilingData 结构体
    // （tiling data 尺寸 = sizeof(GruBlockCellTilingData)，DESIGN §7）。
    REGISTER_TILING_DEFAULT(GruBlockCellTilingData);

    // KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2):
    //   MIX 任务类型——1 AIC : 2 AIV 固有配比（DESIGN §10.1）。⚠ 不能写
    //   __mix__(1,2) 属性形式（框架对入口改名后属性形式被拒），也不能不写
    //   （arch35 不自动推导任务类型）。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // fp32-only 唯一模板实例：TPL 单档（DESIGN §6），dtype 恒为
    // GRU_BLOCK_CELL_TPL_FP32(=0)。
    static_assert(dtype == GRU_BLOCK_CELL_TPL_FP32, "GruBlockCell is fp32-only (DESIGN section 6)");

    // SoC 状态初始化（MIX 跨核通信前置）。
    AscendC::InitSocState();

    // TilingData 结构体注册 + 反序列化（真实调用，链路有效性验收点）：
    // 从 tiling buffer 读出 host 侧 TilingFunc 填写的 GruBlockCellTilingData。
    GET_TILING_DATA_WITH_STRUCT(GruBlockCellTilingData, td, tiling);

    // 空判/上界提前返回：B/I/H ≤ 0 / 超 2^31−1 / 未启用核（host §9.3 gate 已拒，
    // 此处防御——上界为 int64→uint32 窄化回绕防线，见 tiling_struct.h
    // GRU_BLOCK_CELL_MAX_DIM 注释）。本算子无 GM workspace（DESIGN-BRANCH-0 §8：
    // 中间量全走片上），workspace 形参不消费。
    if (td.batchSize <= 0 || td.inputSize <= 0 || td.hiddenSize <= 0 || td.coreNumUsed <= 0 ||
        td.batchSize > GRU_BLOCK_CELL_MAX_DIM || td.inputSize > GRU_BLOCK_CELL_MAX_DIM ||
        td.hiddenSize > GRU_BLOCK_CELL_MAX_DIM) {
        return;
    }

    GruBlockCellKernel<float> op;
    op.Init(x, hPrev, wRu, wC, bRu, bC, r, u, c, h, &td);
    op.Process();
}

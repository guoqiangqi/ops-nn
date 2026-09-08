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
//   核函数签名与 docs/gru_block_cell/develop/proto.md §3「kernel 函数签名」
//   一致：template <uint32_t dtype> + 10 个 GM_ADDR 张量入参（6 入 4 出，顺序与
//   OpDef 注册一致）+ workspace + tiling。
//
// Task 29（本文件当前状态）——kernel 数值计算链落地：
//   - KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)：MIX 任务类型（算子框架
//     会对入口改名，__mix__(1,2) 属性形式会被直接拒绝；宏形式承载 1 AIC : 2 AIV
//     的固有配比，DESIGN §10.1 编译宏注释）；
//   - 空判提前返回：B/I/H ≤ 0 时直接返回（host tiling gate 已保证 ≥ 1，kernel 侧
//     防御性复检，DESIGN §2.4 空 tensor 拒绝）；
//   - GET_TILING_DATA_WITH_STRUCT 反序列化 host TilingFunc 填写的
//     GruBlockCellTilingData（Task 22 起的注册链保持不变）；
//   - GruBlockCellKernel<float> Init/Process：真实计算链（arch35/
//     gru_block_cell_kernel.h，DESIGN §10 / DESIGN-BRANCH-0 §3–§5）。
//
// CONTENTS:
//   - template <uint32_t dtype> __global__ __aicore__ void gru_block_cell(...)
//     —— Kernel Entry（对齐 proto.md §3 / DESIGN §10.1）
//   - [REF_SAMPLE] 原样例入口计算逻辑（注释保留）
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
#include "gru_block_cell_kernel.h"        // GruBlockCellKernel（DESIGN §10 MIX 实现，Task 29）

// ===========================================================================
// Kernel Entry — 签名对齐 proto.md §3 / DESIGN §10.1：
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

    // 空判提前返回：B/I/H ≤ 0 / 未启用核（host §9.3 gate 已拒，此处防御）。
    // 本算子无 GM workspace（DESIGN-BRANCH-0 §8：中间量全走片上），workspace
    // 形参不消费。
    if (td.batchSize <= 0 || td.inputSize <= 0 || td.hiddenSize <= 0 || td.coreNumUsed <= 0) {
        return;
    }

    GruBlockCellKernel<float> op;
    op.Init(x, hPrev, wRu, wC, bRu, bC, r, u, c, h, &td);
    op.Process();
}

// ===========================================================================
// [REF_SAMPLE] 原样例 kernel 入口（scale_custom 范式：3 入 / 1 出 + RANK 模板分发 +
// GruBlockCellKernel<DTYPE_X, RANK> Init/Process 计算链）——Task 18 原型改造时整段
// 降级为注释保留，供后续任务对照样例结构；生产入口以上方 proto.md 对齐版为准
// （gru_block_cell 的真实计算按 DESIGN §10 MIX cube+vector 重写，不复活本样例）。
// 注：样例的 RANK {4,8} 双档 TPL 与 TilingData<RANK> 模板结构体已于 Task 22 按
// DESIGN §6/§7 重构为 fp32 单档 + 非模板 GruBlockCellTilingData，本注释块仅作
// 历史参照，类型名（TilingData4/TilingData8、GruBlockCellTilingData<RANK>）已不存在。
// ===========================================================================
// template<int RANK>
// __global__ __aicore__ void gru_block_cell(
//     GM_ADDR x, GM_ADDR scale_in, GM_ADDR bias,
//     GM_ADDR y,
//     GM_ADDR workspace, GM_ADDR tiling)
// {
//     // Bundle input pointers into an array for the kernel.
//     // Index: 0=x, 1=scale, 2=bias (may be null/unused if has_bias==0)
//     GM_ADDR ins[3]   = {x, scale_in, bias};
//     // Bundle output pointers: index 0=y
//     GM_ADDR outs[1]  = {y};
//
//     REGISTER_NONE_TILING;
//
//     KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
//
//     // Compile-time dispatch based on RANK template parameter.
//     if constexpr (RANK == 4) {
//         // Rank ≤ 4: use GruBlockCellTilingData<4>
//         GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
//         // DTYPE_X expands to the actual data type (float, half, bfloat16)
//         GruBlockCellKernel<DTYPE_X, 4> kernel;
//         kernel.Init(ins, outs, &td);
//         kernel.Process();
//     } else {
//         // Rank 5-8: use GruBlockCellTilingData<8>
//         GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
//         GruBlockCellKernel<DTYPE_X, 8> kernel;
//         kernel.Init(ins, outs, &td);
//         kernel.Process();
//     }
// }

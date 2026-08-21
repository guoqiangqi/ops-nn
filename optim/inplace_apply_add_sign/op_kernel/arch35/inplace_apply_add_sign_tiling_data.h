/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_apply_add_sign_tiling_data.h
 * \brief inplace_apply_add_sign tiling data head file
 */
#ifndef INPLACE_APPLY_ADD_SIGN_TILING_DATA_H
#define INPLACE_APPLY_ADD_SIGN_TILING_DATA_H

#include <cstdint>

// —— 常量（来源：§2.1 接口 / §10 Kernel 类声明）——
constexpr int64_t INPLACE_APPLY_ADD_SIGN_MAX_INPUT_SLOTS  = 7;  // var, m, lr, alpha, sign_decay, beta, grad
constexpr int64_t INPLACE_APPLY_ADD_SIGN_MAX_OUTPUT_SLOTS = 2;  // var_out, m_out

// InplaceApplyAddSignTilingData — EleWise 展平 1D，非模板化（无 RANK 参数）
// 与 §6 TilingKey DTYPE 参数配合：Host 据 var.dtype 设 TilingKey，Kernel 据 T 模板参数选 Compute 路径
struct InplaceApplyAddSignTilingData {
    // ===== 多核切分字段（来源：EleWise tiling.md §一，Host 多核切分步骤）=====
    int64_t dim0;                      // 元素总数量 = ∏(var.shape)，var/m/grad 展平后总元素数
    int32_t coreNum;                   // 实际使用的核数 = min(计算核数, 平台可用核数)
    int64_t blockFormer;               // 每个核的基础元素数（对齐到 512 元素，ELEM_ALIGN_FACTOR）
    int64_t blockNum;                  // 虚拟 block 数量 = (dim0 + blockFormer - 1) / blockFormer

    // ===== UB 切分字段（来源：EleWise tiling.md §二，Host UB 切分步骤）=====
    int64_t ubFormer;                  // 每个 UB 块的基础大小（256B 对齐，Vector 指令最优）
    int64_t ubLoopOfFormerBlock;       // 首块的 UB 循环次数 = (blockFormer + ubFormer - 1) / ubFormer
    int64_t ubTailOfFormerBlock;       // 首块的尾部大小 = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer
    int64_t ubLoopOfTailBlock;         // 尾块的 UB 循环次数 = (blockTail + ubFormer - 1) / ubFormer
    int64_t ubTailOfTailBlock;         // 尾块的尾部大小 = blockTail - (ubLoopOfTailBlock - 1) * ubFormer

    // ===== 标量参数字段（来源：Host Tiling 从 lr/alpha/sign_decay/beta rank=0 tensor 读取标量值）=====
    // 统一以 FP32 存储：FP32 分支直接使用；FP16/BF16 升精度分支在 FP32 域计算后 Cast 回原 dtype
    float    lrFp32;                   // lr 标量值（从 lr tensor 读取，转 FP32 存储）
    float    alphaFp32;                // alpha 标量值
    float    signDecayFp32;            // sign_decay 标量值
    float    betaFp32;                 // beta 标量值
    float    oneMinusBetaFp32;         // 1 - beta（Host 预计算，避免 Kernel 重复计算）

    // ===== 空 tensor 标志 =====
    int64_t  isEmpty;                  // 空 tensor 标志：numel == 0 时为 1，否则为 0；Kernel Process 检查后短路

    // ===== 标量有效性标志 =====
    int32_t  scalarsValid;             // 1 = TilingData 标量来自真实 tensor 数据（aclnn 路径）；
                                       // 0 = 标量为默认零值（TTK binary-tiling 编译期路径，无 tensor 数据）；
                                       // Kernel 检查此标志决定是否从 GM 重读标量。
};

#endif // INPLACE_APPLY_ADD_SIGN_TILING_DATA_H

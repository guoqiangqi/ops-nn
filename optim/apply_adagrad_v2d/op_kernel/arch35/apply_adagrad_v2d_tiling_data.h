/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_adagrad_v2d_tiling_data.h
 * \brief TilingData 结构体定义（RegBase 标准 C++ struct）
 *
 * 包含多核切分参数、UB 切分参数和标量参数。
 * 详见 DESIGN.md §3.3 TilingData 结构体。
 */

#ifndef _APPLY_ADAGRAD_V2D_TILING_DATA_H_
#define _APPLY_ADAGRAD_V2D_TILING_DATA_H_

struct ApplyAdagradV2DTilingData {
    // === 多核切分参数 ===
    int64_t dim0 = 0;                // 元素总数量（所有维度展平）
    int32_t coreNum = 0;             // 实际使用核数
    int64_t blockFormer = 0;         // 每核基础元素数（512 元素对齐）
    int64_t blockNum = 0;            // 虚拟 block 数量

    // === UB 切分参数 ===
    int64_t ubFormer = 0;            // UB tile 基础大小（256B 对齐后的元素数）
    int64_t ubLoopOfFormerBlock = 0; // 首 block UB 循环次数
    int64_t ubTailOfFormerBlock = 0; // 首 block 尾部元素数
    int64_t ubLoopOfTailBlock = 0;   // 尾 block UB 循环次数
    int64_t ubTailOfTailBlock = 0;   // 尾 block 尾部元素数

    // === 标量参数 ===
    float lr = 0.01f;                // 学习率标量
    float epsilon = 1.0e-10f;        // 数值稳定性参数（> 0）
    int32_t updateSlots = 1;         // 是否更新 accum（1=true, 0=false）
                                    // 使用 int32_t 而非 bool 以确保 Tiling 序列化对齐
};

#endif // _APPLY_ADAGRAD_V2D_TILING_DATA_H_

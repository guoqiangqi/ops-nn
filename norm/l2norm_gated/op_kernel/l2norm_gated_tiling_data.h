/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file l2norm_gated_tiling_data.h
 * \brief l2norm_gated 的 tiling 数据结构（host 侧填充，kernel 侧读取）。
 *
 * kernel 侧 dispatch 由 TILING_KEY_VAR 编译期完成，不读 doubleBuffer 字段。
 */
#ifndef L2NORM_GATED_TILING_DATA_H
#define L2NORM_GATED_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace L2normGated {
    constexpr uint64_t STRUCT_ALIGNAS = 8;
    #pragma pack(push, 8)
    struct alignas(STRUCT_ALIGNAS) L2normGatedTilingData {
        int64_t M;                 // 输入行数（输入 flatten 为 [M, N] 后的 M）
        int64_t N;                 // 输入列数（hidden_size）
        int64_t groupSize;         // 单组列数（group_size，默认 = N，即单组）
        int64_t ngroups;           // N / groupSize
        int64_t groupAligned;      // 对齐到 ALIGN_SIZE 的 groupSize（要求 groupSize % 16 == 0，故 == groupSize）
        int64_t tileRows;          // UB 内单 tile 行数
        float   eps;               // epsilon
        int16_t hasBias;           // 是否有 bias
        int16_t hasZ;              // 是否有门控 z
        int16_t normBeforeGate;    // 门控位置：1=先归一化后门控(post-gate)，0=先门控后归一化(pre-gate，默认)
        int16_t isRmsNorm;         // 1=RMSNorm，0=LayerNorm（含均值）
        int16_t dtype;             // 0=bfloat16, 1=float16（fp32 暂不支持，见 README D6）
        int16_t doubleBuffer;      // 1=Branch B 双缓冲（bufferNum=2，tileRows 减半）；0=Branch A 单缓冲
    };
    #pragma pack(pop)
}  // namespace L2normGated

#endif  // L2NORM_GATED_TILING_DATA_H

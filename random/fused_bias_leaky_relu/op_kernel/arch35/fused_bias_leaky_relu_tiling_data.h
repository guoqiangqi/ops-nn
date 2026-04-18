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
 * \file fused_bias_leaky_relu_tiling_data.h
 * \brief fused_bias_leaky_relu tiling data struct
 */

#ifndef FUSED_BIAS_LEAKY_RELU_TILING_DATA_H
#define FUSED_BIAS_LEAKY_RELU_TILING_DATA_H

struct FusedBiasLeakyReluTilingData {
    uint32_t needCoreNum;       // 需要的核数
    uint64_t totalElements;     // 总元素数
    uint64_t perCoreElements;   // 单核处理元素数（普通核）
    uint64_t lastCoreElements;  // 尾核处理元素数
    float scale;                // 缩放因子（float32）
    float negativeSlope;        // 负斜率（float32）
};

#endif // FUSED_BIAS_LEAKY_RELU_TILING_DATA_H
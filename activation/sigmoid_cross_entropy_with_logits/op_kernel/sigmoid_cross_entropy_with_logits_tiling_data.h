/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_tiling_data.h
 * \brief Tiling data structure for SigmoidCrossEntropyWithLogits kernel.
 */

#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_DATA_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_DATA_H

#include <cstdint>

struct SigmoidCrossEntropyWithLogitsTilingData {
    // 多核分片信息
    int64_t bigCoreDataNum;      // 前 tailBlockNum 个 core 的数据量（元素数）
    int64_t smallCoreDataNum;    // 其余 core 的数据量（元素数）
    int64_t tailBlockNum;        // big-core 的数量

    // 分 tile 信息
    int64_t tileDataNum;         // 每个 tile 处理的元素数（对齐后，用于 UB 分配和 vec 指令）
    int64_t finalBigTileNum;     // big-core 需要处理的 tile 数
    int64_t finalSmallTileNum;   // small-core 需要处理的 tile 数
    int64_t bigTailDataNum;      // big-core 最后一个 tile 的实际元素数
    int64_t smallTailDataNum;    // small-core 最后一个 tile 的实际元素数

    // 算子属性
    uint32_t reduction;          // 归约方式: 0-none, 1-mean, 2-sum
};

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_DATA_H
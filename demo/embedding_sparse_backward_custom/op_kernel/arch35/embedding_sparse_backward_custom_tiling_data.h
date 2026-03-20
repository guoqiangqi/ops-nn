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
 * \file embedding_sparse_backward_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __EMBEDDING_SPARSE_BACKWARD_CUSTOM_TILLING_DATA_H__
#define __EMBEDDING_SPARSE_BACKWARD_CUSTOM_TILLING_DATA_H__

#include <stdint.h>

struct EmbeddingSparseBackwardCustomTilingData {
    uint32_t numWeights;         // 权重数量
    int32_t paddingIdx;          // 填充索引
    uint32_t scaleGradByFreq;    // 是否按频率缩放梯度
    uint32_t indicesPerCore;     // 每个核心处理的索引数
    uint32_t embeddingDim;       // 嵌入维度
    uint32_t vecLen;             // 向量长度 (256 / sizeof(float) = 64)
    uint32_t usedCoreNum;        // 使用的核心数
    uint32_t totalIndices;       // 总索引数
};
#endif

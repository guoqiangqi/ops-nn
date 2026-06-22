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
 * \file embedding_dense_grad_tiling_data.h
 * \brief EmbeddingDenseGrad TilingData（experimental 平铺结构体风格）
 */

#ifndef __EMBEDDING_DENSE_GRAD_TILING_DATA_H__
#define __EMBEDDING_DENSE_GRAD_TILING_DATA_H__

struct EmbeddingDenseGradTilingData {
    // 行分核（按 grad 行均分，前 formerRowRepTime 个核多 1 行）
    uint64_t usedCoreNum = 0;
    uint64_t gradRow = 0;          // grad 总行数 = sort_indices 元素数
    uint64_t formerRowNum = 0;     // 前段核每核行数
    uint64_t tailRowNum = 0;       // 尾段核每核行数
    uint64_t formerRowRepTime = 0; // 行数为 formerRowNum 的核数

    // 算子属性
    uint64_t numWeights = 0;
    uint64_t embeddingDim = 0;     // D
    int64_t paddingIdx = -1;
    uint64_t scaleGradByFreq = 0;

    // D 对齐信息：tailDim==0 时走 32B 对齐主路径，否则单核标量 fallback
    uint64_t alignedDim = 0;       // D/8*8
    uint64_t tailDim = 0;          // D%8

    // 大 D 按列切块（块宽 8 对齐；最后一块为 tailEmbeddingDim，可为 0）
    uint64_t formerDimRepTime = 0;   // 宽 formerEmbeddingDim 的块数
    uint64_t formerEmbeddingDim = 0;
    uint64_t tailEmbeddingDim = 0;

    // UB 批量参数（结构上预留批量行搬运优化）
    uint64_t rowsPerLoop = 0;      // 每次搬入 UB 的 grad 行数
    uint64_t idxPerLoop = 0;       // 每次搬入 UB 的 sort_indices 数

    // workspace（单位字节）：[counts (numWeights+8)*4][sync usedCoreNum*32]
    uint64_t countWsLen = 0;
    uint64_t syncWsLen = 0;

    // scale 第二阶段按 numWeights 均分核（8 行对齐）
    uint64_t scaleWeightPerCore = 0;
};

#endif // __EMBEDDING_DENSE_GRAD_TILING_DATA_H__

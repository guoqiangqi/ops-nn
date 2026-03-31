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
 * \file softmax_grad_tiling_data.h
 * \brief Tiling data structure for SoftmaxGrad operator
 *
 * This structure contains all parameters needed by the kernel to perform
 * data partitioning across AI Cores and within each core.
 */

#ifndef SOFTMAX_GRAD_TILING_DATA_H_
#define SOFTMAX_GRAD_TILING_DATA_H_

struct SoftmaxGradTilingData {
    // 总体参数
    uint64_t totalElements;       // 总元素数 (shape 所有维度的乘积)

    // Tile 参数
    uint64_t tileDataNum;         // 每个 tile 处理的元素数

    // 核间分配参数
    uint64_t bigCoreNum;          // 大核数量 (前 bigCoreNum 个核是大核)
    uint64_t smallCoreDataNum;    // 小核处理的元素数
    uint64_t bigCoreDataNum;      // 大核处理的元素数
    uint64_t smallTileNum;        // 小核的 tile 数量
    uint64_t bigTileNum;          // 大核的 tile 数量

    // 尾块处理参数
    uint64_t smallTailDataNum;    // 小核尾块数据量
    uint64_t bigTailDataNum;      // 大核尾块数据量
    uint64_t tailBlockNum;        // 尾块数量 (0 或 1)

    // 归约参数 (Phase 1: axis=-1)
    int64_t axis;                 // 归约轴 (-1 表示最后一维)
    uint64_t axisSize;            // 归约轴的大小 (最后一维的长度)
    uint64_t sumTmpBufferSize;    // Sum API 所需的临时buffer大小 (字节)
};

#endif  // SOFTMAX_GRAD_TILING_DATA_H_

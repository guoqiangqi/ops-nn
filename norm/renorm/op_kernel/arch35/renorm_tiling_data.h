/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _RENORM_TILING_DATA_H_
#define _RENORM_TILING_DATA_H_

#include <cstdint>

// normMode 枚举
// 0: p > 0 且 p != inf (p-范数)
// 1: p = 0 (非零计数，0-范数)
// 2: p = inf (最大绝对值，inf-范数)
// 3: maxNorm = 0 (直接输出全零)

struct RenormTilingData {
    int64_t totalElements = 0;      // 输入总元素数
    int64_t dim = 0;                // 保留维度（正值），沿此轴切片
    int64_t sliceCount = 0;         // 子张量个数 = shape[dim]
    int64_t blockSize = 0;          // 每个连续段大小 = prod(shape[dim+1:])
    int64_t numBlocks = 0;          // 块数 = prod(shape[:dim])
    int64_t tileLength = 0;         // chunk 大小（元素数）
    int64_t slicesPerCore = 0;      // 每核处理的子张量数
    float p = 0.0f;                 // 范数幂次
    float maxNorm = 0.0f;           // 最大范数值
    float eps = 0.0f;               // 防除零极小值
    int32_t normMode = 0;           // 场景分支标识
};

#endif // _RENORM_TILING_DATA_H_

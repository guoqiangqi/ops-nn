/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_DUAL_LEVEL_MX_QUANT_TILINGDATA_H
#define DYNAMIC_DUAL_LEVEL_MX_QUANT_TILINGDATA_H

#include <cstdint>

struct DynamicDualLevelMxQuantTilingData {
    int64_t tilingKey;
    int64_t totalCoreNum;               // 总核数
    int64_t usedCoreNum;                // 实际使用的核数
    int64_t ubSize;                     // UB大小
    int64_t roundMode;                  // 数据类型转换的模式
    int64_t level0BlockSize;            // level0量化的块大小
    int64_t level1BlockSize;            // level1量化的块大小
    int64_t rowSize;                    // 行长度
    int64_t colSize;                    // 列长度
    int64_t blockSizeRow;               // 行方向的基本块大小 512
    int64_t blockSizeCol;               // 列方向的基本块大小 1
    int64_t rowBlockNum;                // 行方向基本块的个数
    int64_t colBlockNum;                // 列方向基本块的个数
    int64_t rowTileNum;                 // 行方向分核循环次数
    int64_t colTileNum;                 // 列方向分核循环次数
    int64_t normalTileRowBlockNum;      // 正常核行方向基本块个数
    int64_t normalTileColBlockNum;      // 正常核列方向基本块个数
    int64_t tailTileRowBlockNum;        // 尾块核行方向基本块个数
    int64_t tailTileColBlockNum;        // 尾块核列方向基本块个数
    int64_t normalTileRowSize;          // 正常核行方向长度
    int64_t tailTileRowSize;            // 尾块核行方向长度
    int64_t normalTileRowLoopNum;       // 正常核内行方向循环次数
    int64_t normalTileColLoopNum;       // 正常核内列方向循环次数
    int64_t tailTileRowLoopNum;         // 尾块核内行方向循环次数
    int64_t tailTileColLoopNum;         // 尾块核内列方向尾循环次数
    int64_t ubFactor;                   // ub内最多处理多少个基本块
    int64_t tailAlignNum;               // 尾核尾块补齐个数 0-整除，1-128，2-256，3-384，4-512
    int64_t copyMethod;                 // 核内搬入模式 0-多行搬入，1-单行搬入
    int64_t needSmoothScale;            // 是否需要进行smooth scale
    int64_t dstType;                    // 目标数据类型
    int64_t scaleAlg;                   // 二级量化scale的计算方法
    float dstTypeMax;                   // 目标数据类型最大值
    float invDstTypeMax;                // 目标数据类型最大值的倒数
};

#endif // DYNAMIC_DUAL_LEVEL_MX_QUANT_TILINGDATA_H
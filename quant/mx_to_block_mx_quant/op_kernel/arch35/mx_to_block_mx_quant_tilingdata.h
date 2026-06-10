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
 * \file mx_to_block_mx_quant_tilingdata.h
 * \brief TilingData structure for MxToBlockMxQuant operator.
 */

#ifndef OPS_NN_MX_TO_BLOCK_MX_QUANT_TILINGDATA_H
#define OPS_NN_MX_TO_BLOCK_MX_QUANT_TILINGDATA_H

#include <cstdint>

struct MxToBlockMxQuantTilingData {
    int64_t ubSize{0};              // UB大小（字节）
    int64_t dstType{0};             // 输出数据类型
    int64_t totalCoreNum{0};        // AIV核总数
    int64_t usedCoreNum{0};         // 实际使用的核数
    int64_t rowTileNum{0};          // 行方向切核数
    int64_t colTileNum{0};          // 列方向切核数
    int64_t batchNum{0};            // 原始shape的batch大小
    int64_t rowNum{0};              // 兜底模板中是原始shape行大小，其他模板中是合并后的行大小
    int64_t colNum{0};              // 原始shape列大小
    int64_t colNormalBlockNum{0};   // 列方向头核处理的块数（按512为单位）
    int64_t colTailLen{0};          // 列方向尾块长度
    int64_t rowNormalBlockNum{0};   // 行方向头核处理的块数（按64为单位）
    int64_t rowTailLen{0};          // 行方向尾块长度
    int64_t rowBlockNumPerBatch{0}; // 单batch行方向基本块的数量
    int64_t rowBlockNum{0};         // 行方向基本块的数量（rowBlockNumPerBatch * batchNum）
    int64_t colBlockNum{0};         // 合并后列方向基本块的数量
    int64_t rowScaleNum{0};         // 原始mxscale行方向做Reduce之后的数量
    int64_t colScaleNum{0};         // 原始mxscale列方向合并最后两维的数量
    int64_t scaleMaxUbBlockNum{1};  // UB能放下的最大scale数（64×32）
};

#endif // OPS_NN_MX_TO_BLOCK_MX_QUANT_TILINGDATA_H

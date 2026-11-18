/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_block_quant_tiling_data.h
 * \brief A5系tiling数据布局。
 *
 * 字段与op_host/dynamic_block_quant_tiling.h中DynamicBlockQuantTilingData的公共标量字段一致（每字段8字节
 * 槽位，不含A2/A3专属的perCoreRowNum与尾块数组），供apt入口及A5 kernel使用；host侧经
 * GetTilingData<DynamicBlockQuantArch35TilingData>写入并按sizeof声明尺寸（248字节）。
 */

#ifndef DYNAMIC_BLOCK_QUANT_ARCH_TILING_DATA_H
#define DYNAMIC_BLOCK_QUANT_ARCH_TILING_DATA_H

#include <cstdint>

struct DynamicBlockQuantArch35TilingData {
    int64_t tilingKey;
    int64_t totalCoreNum;
    int64_t ubSize;
    int64_t vfLen;
    float minScale;
    int64_t roundMode;
    int64_t dstType;
    int64_t blockSizeRow;
    int64_t blockSizeCol;
    float dstTypeMax;
    int64_t batchNum;
    int64_t rowNum;
    int64_t colNum;
    int64_t singleBatchRowBlockLoopNum;
    int64_t rowBlockLoopNum;
    int64_t colBlockLoopNum;
    int64_t rowUbBlockLoopNum;
    int64_t colUbBlockLoopNum;
    int64_t rowUbFactor;
    int64_t colUbFactor;
    int64_t usedCoreNum;
    int64_t rowTileNum;
    int64_t colTileNum;
    int64_t normalCoreRowTileNum;
    int64_t normalCoreColTileNum;
    int64_t tailCoreRowTileNum;
    int64_t tailCoreColTileNum;
    int64_t rowNormalCoreNum;
    int64_t colNormalCoreNum;
    int64_t rowTailCoreNum;
    int64_t colTailCoreNum;
};
#endif // DYNAMIC_BLOCK_QUANT_ARCH_TILING_DATA_H

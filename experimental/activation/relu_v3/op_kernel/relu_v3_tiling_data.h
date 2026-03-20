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
 * \file relu_v3_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __RELU_V3_TILLING_DATA_H__
#define __RELU_V3_TILLING_DATA_H__

struct ReluV3TilingData {
    // Flattened input element count: N = prod(shape)
    int64_t totalLength;
    // Elements processed per block/tile, aligned to 256.
    int64_t blockLen;
    // totalBlocks = ceil(totalLength / blockLen)
    int64_t totalBlocks;
    // Active core count: min(physicalCoreNum, totalBlocks)
    int64_t blockNum;
    // Base loop count for each core: floor(totalBlocks / blockNum)
    int64_t loopCount;
    // Number of big cores that execute (loopCount + 1)
    int64_t bigCoreCount;
    // Tail element count in the final (possibly partial) block.
    int64_t tailElementCount;
    // tmp buffer mode:
    // 0: no tmp buffer.
    // 1: one float tmp buffer (bf16 path).
    // 2: one float + one half tmp buffer (int8/uint8 path).
    int64_t tmpBufMode;
};
#endif

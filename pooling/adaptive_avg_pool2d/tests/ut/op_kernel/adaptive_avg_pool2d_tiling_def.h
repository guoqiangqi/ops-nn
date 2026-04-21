/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADAPTIVE_AVG_POOL2D_STRUCT_H_
#define ADAPTIVE_AVG_POOL2D_STRUCT_H_

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"

namespace AdaptiveAvgPool2dOp {

constexpr uint64_t TPL_INT32_UINT32 = 0;
constexpr uint64_t TPL_INT64_UINT64 = 1;
constexpr uint64_t TPL_SMALL_KERNEL = 0;
constexpr uint64_t TPL_BIG_KERNEL = 1;
constexpr uint64_t TPL_SIMT_KERNEL = 2;
constexpr uint64_t TPL_BIG_KERNEL_MULTI_COPY = 3;

#pragma pack(1)
class AdaptivePool2dSmallKernelTilingData {
public:
    int64_t hIn = 1;
    int64_t wIn = 1;
    int64_t hOut = 1;
    int64_t wOut = 1;
    int64_t useCoreNum = 1;
    int64_t blockFactor = 1;
    int64_t blockTail = 1;
    int64_t ncFactor = 1;
    int64_t hoFactor = 1;
    int64_t woFactor = 1;
    int64_t ncOuter = 1;
    int64_t hoOuter = 1;
    int64_t woOuter = 1;
    int64_t ncTail = 1;
    int64_t hoTail = 1;
    int64_t woTail = 1;
    int64_t inputQueSize = 1;
    int64_t resQue1Size = 1;
    int64_t resQue2Size = 1;
    int64_t maxDimOut = 1;
};

class AdaptivePool2DSimtTilingData {
public:
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
};

class AdaptivePool2dBigKernelTilingData {
public:
    int64_t nc = 1;
    int64_t hInDim = 1;
    int64_t wInDim = 1;
    int64_t hOutDim = 1;
    int64_t wOutDim = 1;
    int64_t blockFactor = 1;
    int64_t blockTail = 1;
    int64_t totalIdx = 1;
    int64_t coreNums = 1;
    int64_t maxCount = 1;
    int64_t batchCount = 1;
};

class AdaptivePool2dBigKernelMultiCopyTilingData {
public:
    int64_t nc = 1;
    int64_t hInDim = 1;
    int64_t wInDim = 1;
    int64_t hOutDim = 1;
    int64_t wOutDim = 1;
    int64_t ncInner = 1;
    int64_t ncOuter = 1;
    int64_t ncTail = 1;
    int64_t hInner = 1;
    int64_t hOuter = 1;
    int64_t hTail = 1;
    int64_t wInner = 1;
    int64_t wOuter = 1;
    int64_t wTail = 1;
    int64_t totalBaseBlockNum = 1;
    int64_t normalCoreProcessNum = 1;
    int64_t usedCoreNum = 1;
    int64_t tailCoreProcessNum = 1;
    int64_t inputBufferBytes = 1;
    int64_t outputBufferBytes = 1;
    int64_t metadataBufferBytes = 1;
};
#pragma pack()

} // namespace AdaptiveAvgPool2dOp

template <typename T>
inline void InitAdaptiveAvgPool2dTilingData(uint8_t *tiling, T *constData)
{
    std::memcpy(constData, tiling, sizeof(T));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)                                                      \
    AdaptiveAvgPool2dOp::AdaptivePool2dSmallKernelTilingData tiling_data;                             \
    InitAdaptiveAvgPool2dTilingData(tiling_arg, &tiling_data)

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)                           \
    tiling_struct tiling_data;                                                                         \
    InitAdaptiveAvgPool2dTilingData(tiling_arg, &tiling_data)

#endif  // ADAPTIVE_AVG_POOL2D_STRUCT_H_

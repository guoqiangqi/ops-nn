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
 * \file max_pool_with_argmax_tiling.h
 * \brief
 */

#ifndef _GE_MAX_POOL_WITH_ARGMAX_TILING_DEF_H_
#define _GE_MAX_POOL_WITH_ARGMAX_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)

struct MaxPoolWithArgmaxNHWCTilingCommonData {
    int64_t cInput = 0;
    int64_t hInput = 0;
    int64_t wInput = 0;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
    int64_t hKernel = 0;
    int64_t wKernel = 0;
    int64_t hStride = 0;
    int64_t wStride = 0;
    int64_t padLeft = 0;
    int64_t padTop = 0;
    int64_t nOutputInner = 0;
    int64_t nOutputTail = 0;
    int64_t nOutputOuter = 0;
    int64_t hOutputInner = 0;
    int64_t hOutputTail = 0;
    int64_t hOutputOuter = 0;
    int64_t wOutputInner = 0;
    int64_t wOutputTail = 0;
    int64_t wOutputOuter = 0;
    int64_t cOutputInner = 0;
    int64_t cOutputTail = 0;
    int64_t cOutputOuter = 0;
    int64_t normalCoreProcessNum = 0;
    int64_t tailCoreProcessNum = 0;
    int64_t usedCoreNum = 0;
    int64_t inputBufferSize = 0;
    int64_t maxValueBufferSize = 0;
    int64_t argmaxBufferSize = 0;
    int64_t isPad = 0;
    int64_t isSplitKernel = 0;
    int64_t hKernelInner = 0;
    int64_t hKernelTail = 0;
    int64_t hKernelOuter = 0;
    int64_t wKernelInner = 0;
    int64_t wKernelTail = 0;
    int64_t wKernelOuter = 0;
    int64_t tilingKey = 0;
};

#pragma pack()

#pragma pack(1)

struct MaxPoolWithArgmaxSimtTilingCommonData {
    int64_t threadNums = 0;
    int64_t blockNums = 0;
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t includeBatchInIndex = 0;
};
#pragma pack()
inline void InitTilingData(uint8_t* tiling, MaxPoolWithArgmaxNHWCTilingCommonData* constData)
{
    memcpy_s(constData, sizeof(MaxPoolWithArgmaxNHWCTilingCommonData), tiling, sizeof(MaxPoolWithArgmaxNHWCTilingCommonData));
}

inline void InitTilingData(uint8_t* tiling, MaxPoolWithArgmaxSimtTilingCommonData* constData)
{
    memcpy_s(constData, sizeof(MaxPoolWithArgmaxSimtTilingCommonData), tiling, sizeof(MaxPoolWithArgmaxSimtTilingCommonData));
}

#endif // MAX_POOL_WITH_ARGMAX_TILING_DEF_H_
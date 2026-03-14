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
 * \file adaptive_avg_pool3d_grad_struct.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_STRUCT_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_STRUCT_H_

#include <cstdint>

namespace AdaptiveAvgPool3dGradOp {

struct AdaptiveAvgPool3dGradSimtTilingData {
    int64_t nDim = 1;
    int64_t cDim = 1;
    int64_t dDim = 1;
    int64_t hDim = 1;
    int64_t wDim = 1;
    int64_t dOut = 1;
    int64_t hOut = 1;
    int64_t wOut = 1;
    int64_t totalLength = 1;
    int64_t tileNum = 1;
    int64_t tileLength = 1;
    int64_t tileLengthTail = 1;
    int64_t blockDim = 1;
};

struct AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35 {
    int64_t dInput = 1;
    int64_t hInput = 1;
    int64_t wInput = 1;

    int64_t dOutput = 1;
    int64_t hOutput = 1;
    int64_t wOutput = 1;

    int64_t highAxisInner = 1;
    int64_t highAxisTail = 1;
    int64_t highAxisOuter = 1;

    int64_t dOutputInner = 1;
    int64_t dOutputTail = 1;
    int64_t dOutputOuter = 1;

    int64_t hOutputInner = 1;
    int64_t hOutputTail = 1;
    int64_t hOutputOuter = 1;

    int64_t wOutputInner = 1;
    int64_t wOutputTail = 1;
    int64_t wOutputOuter = 1;

    int64_t normalCoreProcessNum = 1;
    int64_t tailCoreProcessNum = 1;
    int64_t usedCoreNum = 1;

    int64_t outputBufferSize = 1;
    int64_t gradInputBufferSize = 1;
};

struct AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35 {
    int64_t dInput = 1;
    int64_t hInput = 1;
    int64_t wInput = 1;

    int64_t dOutput = 1;
    int64_t hOutput = 1;
    int64_t wOutput = 1;

    int64_t highAxisInner = 1;
    int64_t highAxisTail = 1;
    int64_t highAxisOuter = 1;
    int64_t highAxisAligned = 1;

    int64_t dOutputInner = 1;
    int64_t dOutputTail = 1;
    int64_t dOutputOuter = 1;

    int64_t hOutputInner = 1;
    int64_t hOutputTail = 1;
    int64_t hOutputOuter = 1;

    int64_t wOutputInner = 1;
    int64_t wOutputTail = 1;
    int64_t wOutputOuter = 1;
    int64_t wOutputAligned = 1;

    int64_t dInputInner = 1;
    int64_t hInputInner = 1;
    int64_t wInputInner = 1;
    int64_t wInputAligned = 1;

    int64_t normalCoreProcessNum = 1;
    int64_t tailCoreProcessNum = 1;
    int64_t usedCoreNum = 1;

    int64_t inputBufferSize = 1;
    int64_t inputTransBufferSize = 1;
    int64_t outputBufferSize = 1;
    int64_t outputTransBufferSize = 1;
};

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_STRUCT_H_
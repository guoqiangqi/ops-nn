/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /* !
 * \file max_pool3d_grad_struct.h
 * \brief max_pool3d_grad  tiling data
 */

#ifndef MAX_POOL_3D_GRAD_STRUCT_H
#define MAX_POOL_3D_GRAD_STRUCT_H

#include "kernel_tiling/kernel_tiling.h"
#include "ascendc/host_api/tiling/template_argument.h"

namespace MaxPool3DGradTiling{
class MaxPool3DGradNCDHWBigKernelTilingData {
public:
    int64_t dInDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t dArgmax = 0;
    int64_t hArgmax = 0;
    int64_t wArgmax = 0;
    int64_t dMax = 0;
    int64_t hMax = 0;
    int64_t wMax = 0;
    int64_t dGrad = 0;
    int64_t hGrad = 0;
    int64_t wGrad = 0;
    int64_t dOutput = 0;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
    int64_t dKernel = 0;
    int64_t hKernel = 0;
    int64_t wKernel = 0;
    int64_t dStride = 0;
    int64_t hStride = 0;
    int64_t wStride = 0;
    int64_t dPad = 0;
    int64_t hPad = 0;
    int64_t wPad = 0;
    int64_t blockFactor = 1;
    int64_t blockTail = 1;
    int64_t totalIdx = 1;
    int64_t coreNums = 1;
    int64_t maxCount = 1;
    int64_t isSigOut = 0;
    int64_t highAxisInner = 0;
    int64_t highAxisTail = 0;
    int64_t highAxisOuter = 0;
    int64_t dOutputInner = 0;
    int64_t dOutputTail = 0;
    int64_t dOutputOuter = 0;
    int64_t hOutputInner = 0;
    int64_t hOutputTail = 0;
    int64_t hOutputOuter = 0;
    int64_t wOutputInner = 0;
    int64_t wOutputTail = 0;
    int64_t wOutputOuter = 0;
    int64_t normalCoreProcessNum = 0;
    int64_t tailCoreProcessNum = 0;
    int64_t usedCoreNum = 0;
    int64_t inputBufferSize = 0;
    int64_t maxValueBufferSize = 0;
    int64_t argmaxBufferSize = 0;
    int64_t isPad = 0;
    int64_t dDilation = 0;
    int64_t hDilation = 0;
    int64_t wDilation = 0;
};
}
#endif //MAX_POOL_3D_GRAD_STRUCT_H
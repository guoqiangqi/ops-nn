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
 * \file avg_pool_v2_grad_tiling_data.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL_3D_GRAD_TILING_DATA_H
#define ADAPTIVE_AVG_POOL_3D_GRAD_TILING_DATA_H

namespace AdaptiveAvgPool3dGrad {
class AdaptiveAvgPool3dGradTilingData {
public:
    int64_t no;
};
class AdaptiveAvgPool3dGradBigKernelTilingData {
public:
    int64_t dInput = 0;
    int64_t hInput = 0;
    int64_t wInput = 0;
    int64_t dOutput = 0;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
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
    int64_t outputBufferSize = 0;
    int64_t gradInputBufferSize = 0;
};
} // namespace AdaptiveAvgPool3dGrad
#endif // ADAPTIVE_AVG_POOL_3D_GRAD_TILING_DATA_H
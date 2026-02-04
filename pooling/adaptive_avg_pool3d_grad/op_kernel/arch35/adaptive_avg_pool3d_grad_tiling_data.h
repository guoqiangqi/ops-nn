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
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t hPooledDim = 0;
    int64_t wPooledDim = 0;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t padHLeft = 0;
    int64_t padHRight = 0;
    int64_t padWLeft = 0;
    int64_t padWRight = 0;
    int64_t countIncludePad = 0;
    int64_t divisorOverride = 0;
};
} // namespace AdaptiveAvgPool3dGrad
#endif // ADAPTIVE_AVG_POOL_3D_GRAD_TILING_DATA_H
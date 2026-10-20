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
 * \file conv2d_demo_api_tiling.h
 * \brief Conv2DDemo API tiling: derives the L0/L1 cut sizes from the platform info.
 *        The demo keeps the algorithm empty on purpose to show how op tiling calls into API tiling.
 */

#ifndef ASCENDC_TIKCFW_TILING_CONV2D_DEMO_API_TILING_H
#define ASCENDC_TIKCFW_TILING_CONV2D_DEMO_API_TILING_H

#include "conv2d_demo/op_kernel/arch35/conv2d_demo_tiling_data.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_base.h"

namespace conv_tiling {
class Conv2dDemoTiling : public ConvTilingBase {
public:
    Conv2dDemoTiling() {};
    explicit Conv2dDemoTiling(const PlatformInfo& platform) : ConvTilingBase(platform) {};
    ~Conv2dDemoTiling() override {};
    int64_t GetTiling(TConv2DDemoTiling &tiling);
    int64_t Compute() override {return 0;};
};
} // namespace conv_tiling

#endif // ASCENDC_TIKCFW_TILING_CONV2D_DEMO_API_TILING_H

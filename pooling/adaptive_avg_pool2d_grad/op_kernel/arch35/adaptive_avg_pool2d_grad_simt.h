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
 * \file adaptive_avg_pool2d_grad_simt.h
 * \brief SIMT kernel placeholder for future implementation
 */

#ifndef ADAPTIVE_AVG_POOL2D_GRAD_SIMT_IMPL_H_
#define ADAPTIVE_AVG_POOL2D_GRAD_SIMT_IMPL_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool2d_grad_struct.h"

namespace AdaptiveAvgPool2dGradOp {
using namespace AscendC;
using namespace ops;

template <typename T, typename INDEX, bool IS_CHANNEL_LAST>
class AdaptiveAvgPool2dGradSimt {
public:
    __aicore__ inline AdaptiveAvgPool2dGradSimt(TPipe* pipe, AdaptiveAvgPool2dGradTilingDataV35* tilingData);

    __aicore__ inline void Init(GM_ADDR gradInput, GM_ADDR y);

    __aicore__ inline void Process();
};

template <typename T, typename INDEX, bool IS_CHANNEL_LAST>
__aicore__ inline AdaptiveAvgPool2dGradSimt<T, INDEX, IS_CHANNEL_LAST>::AdaptiveAvgPool2dGradSimt(
    TPipe* pipe, AdaptiveAvgPool2dGradTilingDataV35* tilingData)
{}

template <typename T, typename INDEX, bool IS_CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool2dGradSimt<T, INDEX, IS_CHANNEL_LAST>::Init(GM_ADDR gradInput, GM_ADDR y)
{}

template <typename T, typename INDEX, bool IS_CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool2dGradSimt<T, INDEX, IS_CHANNEL_LAST>::Process()
{}

} // namespace AdaptiveAvgPool2dGradOp

#endif // ADAPTIVE_AVG_POOL2D_GRAD_SIMT_IMPL_H_
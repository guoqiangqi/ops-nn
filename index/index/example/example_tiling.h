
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
 * \file max_pool3d_grad_with_argmax_simd_tiling.cpp
 * \brief
 */
#include "platform/platform_info.h"
#include "tiling_base/tiling_templates_registry.h"
#include "max_pool3d_grad_tiling.h"

namespace optiling {
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESVERVED_SIZE = 5120;
static constexpr int64_t T3_INT64 = 10;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t THRESHOLD= 2;
static constexpr int64_t KSIZE_THRESHOLD= 4096;

bool MaxPool3DGradNCDHWSmallKernelTiling::IsCapable()
{
    base->InitializationVars(context_, ubSize_, coreNum_);
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW)
    {
        return false;
    }
    if (base->GetBaseData().hProBatchSize >= inputData.hGrad &&
        base->GetBaseData().wProBatchSize >= inputData.wGrad && 
        base->GetBaseData().dProBatchSize >= inputData.dGrad) {
        return false;
    }
    if(inputData.dDilation != 1 || inputData.hDilation != 1 || inputData.wDilation != 1) {
        return false;
    }
    if (base->GetBaseData().dProBatchSize == 1 &&
        base->GetBaseData().hProBatchSize == 1 &&
        base->GetBaseData().wProBatchSize == 1) {
        return inputData.dKernel * inputData.hKernel * inputData.wKernel < KSIZE_THRESHOLD;
    }
    // ub is not enough
    base->GetSplitData().highAxisInner = 1;
    base->GetSplitData().dOutputInner = 1;
    base->GetSplitData().hOutputInner = 1;
    base->GetSplitData().wOutputInner = std::min(inputData.wX, base->GetBaseData().proDataNumInOneBeatT2);
    base->DoBufferCalculate();
    return base->GetSplitData().totalBufferSize <= base->GetBaseData().availableUb;
}

uint64_t MaxPool3DGradNCDHWSmallKernelTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    uint32_t isSimt = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, base->GetSplitData().isCheckRange);
}

ge::graphStatus MaxPool3DGradNCDHWSmallKernelTiling::DoOpTiling()
{
    return base->DoOpTiling(context_);
}

ge::graphStatus MaxPool3DGradNCDHWSmallKernelTiling::PostTiling()
{
    return base->PostTiling(context_, GetTilingKey());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNCDHWSmallKernelTiling, 0);

} // namespace optiling

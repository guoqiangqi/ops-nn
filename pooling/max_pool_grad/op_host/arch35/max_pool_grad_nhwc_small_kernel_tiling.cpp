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
 * \file max_pool_grad_nhwc_small_kernel_tiling.cpp
 * \brief
 */
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_nhwc_small_kernel_tiling.h"
#include "../../../pool_grad_common/op_host/arch35/util.h"

namespace optiling {
using namespace PoolGradNameSpace;

static constexpr int64_t KSIZE_THRESHOLD = 4096;

bool MaxPoolGradNHWCSmallKernelTiling::IsCapable()
{
    // Populate scatterInputData_ from base class inputData
    scatterInputData_.nX = inputData.nX;
    scatterInputData_.cX = inputData.cX;
    scatterInputData_.hX = inputData.hX;
    scatterInputData_.wX = inputData.wX;
    scatterInputData_.nGrad = inputData.nGrad;
    scatterInputData_.cGrad = inputData.cGrad;
    scatterInputData_.hGrad = inputData.hGrad;
    scatterInputData_.wGrad = inputData.wGrad;
    scatterInputData_.hKernel = inputData.hKernel;
    scatterInputData_.wKernel = inputData.wKernel;
    scatterInputData_.hStride = inputData.hStride;
    scatterInputData_.wStride = inputData.wStride;
    scatterInputData_.hPad = inputData.hPad;
    scatterInputData_.wPad = inputData.wPad;
    scatterInputData_.hDilation = inputData.hDilation;
    scatterInputData_.wDilation = inputData.wDilation;
    scatterInputData_.ceilMode = inputData.ceilMode;
    scatterInputData_.gradShapeSize = inputData.gradShapeSize;
    scatterInputData_.inputDtype = inputData.inputDtype;
    scatterInputData_.inputFormat = inputData.inputFormat;
    scatterInputData_.isInt32Meet = inputData.isInt32Meet;

    base->InitializationVars(context_, ubSize_, coreNum_);

    if (inputData.inputFormat != ge::Format::FORMAT_NHWC) {
        OP_LOGI("IsCapable", "inputFormat error");
        return false;
    }
    if (inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "hDilation:%ld, wDilation:%ld",
                inputData.hDilation, inputData.wDilation);
        return false;
    }
    bool ksizeCheck = true;
    if (base->GetBaseData().hProBatchSize == 1 &&
        base->GetBaseData().wProBatchSize == 1) {
        ksizeCheck = inputData.hKernel * inputData.wKernel < KSIZE_THRESHOLD;
    }
    // Minimum UB check: highAxisInner=1, hOutputInner=1, wOutputInner=min(wX, proDataNumInOneBeatT2)
    base->GetSplitData().highAxisInner = 1;
    base->GetSplitData().hOutputInner = 1;
    base->GetSplitData().wOutputInner = std::min(inputData.wX, base->GetBaseData().proDataNumInOneBeatT2);
    base->DoBufferCalculate();
    OP_LOGI("IsCapable", "ksizeCheck:%d, totalBufferSize:%ld, availableUb:%ld",
            ksizeCheck, base->GetSplitData().totalBufferSize, base->GetBaseData().availableUb);
    return ksizeCheck && base->GetSplitData().totalBufferSize <= base->GetBaseData().availableUb;
}

uint64_t MaxPoolGradNHWCSmallKernelTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 1;
    uint32_t isSimt = 0;
    uint32_t isBigKernel = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, base->GetSplitData().isCheckRange, isBigKernel);
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::DoOpTiling()
{
    return base->DoOpTiling(context_);
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::PostTiling()
{
    return base->PostTiling(context_, GetTilingKey());
}

REGISTER_OPS_TILING_TEMPLATE(MaxPoolGrad, MaxPoolGradNHWCSmallKernelTiling, 10);
} // namespace optiling
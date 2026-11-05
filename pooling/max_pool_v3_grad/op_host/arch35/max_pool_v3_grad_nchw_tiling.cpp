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
 * \file max_pool_v3_grad_nchw_tiling.cpp
 * \brief NCHW small-kernel tiling template for MaxPoolV3Grad.
 */

#include "op_host/tiling_templates_registry.h"
#include "max_pool_v3_grad_nchw_tiling.h"

namespace optiling {

void MaxPoolV3GradNCHWTilingHelper::DoBufferCalculate()
{
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    int64_t wInputAligned = Ops::Base::CeilAlign(
        splitData.wOutputInner + ((inputData->wKernel - KERNEL_OFFSET) * inputData->wDilation) * DOUBLE,
        baseData.maxDataNumInOneBlock);

    int64_t inputPlaneSizeHW = hInputInner * wInputInnerAligned;
    int64_t outputPlaneSizeHW = splitData.hOutputInner * wOutputInnerAligned;

    splitData.inputBufferSize = splitData.highAxisInner *
                                (splitData.hOutputInner +
                                 ((inputData->hKernel - KERNEL_OFFSET) * inputData->hDilation) * DOUBLE) *
                                wInputAligned * baseData.inputBytes;
    splitData.gradBufferSize = splitData.highAxisInner * inputPlaneSizeHW * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * inputPlaneSizeHW *
                                 (inputData->isInt32Meet ? INT64_SIZE : INT32_SIZE);
    const bool isFpCompute = inputData->inputDtype == ge::DT_FLOAT || inputData->inputDtype == ge::DT_FLOAT16 ||
                             inputData->inputDtype == ge::DT_BF16;
    const int64_t outputBytes = isFpCompute ? FLOAT32_SIZE : baseData.inputBytes;
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * outputBytes;

    int64_t tmpTotalBufferSize = splitData.inputBufferSize + splitData.outputBufferSize + splitData.gradBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER + splitData.argmaxBufferSize;
    if (baseData.isPad == 1) {
        splitData.totalBufferSize += splitData.inputBufferSize;
    }
}

bool MaxPoolV3GradNCHWTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCHW || inputData.hDilation != 1 || inputData.wDilation != 1 ||
        inputData.isInt32Meet != 0) {
        return false;
    }
    if (inputData.hKernel * inputData.wKernel >= KSIZE_THRESHOLD) {
        return false;
    }
    if (inputData.nX <= 0 || inputData.cX <= 0 || inputData.hX <= 0 || inputData.wX <= 0 || inputData.hGrad <= 0 ||
        inputData.wGrad <= 0) {
        return false;
    }

    hwInfo.coreNum = coreNum_;
    hwInfo.ubSize = ubSize_;
    commonTiling.InitializationVars(context_, &hwInfo);
    return commonTiling.CheckUBSize();
}

void MaxPoolV3GradNCHWTilingHelper::SetTilingData(gert::TilingContext* context, uint64_t key)
{
    // H/W 只有一个 tile 时 argmax 不会落到 tile 外，可关闭 kernel 侧越界过滤。
    if (splitData.isCheckRange == 1 && splitData.hOutputOuter == 1 && splitData.wOutputOuter == 1) {
        splitData.isCheckRange = 0;
    }
    MaxPoolGradNCHWTilingCommon::SetTilingData(context, key);
}

ge::graphStatus MaxPoolV3GradNCHWTiling::DoOpTiling()
{
    hwInfo.coreNum = coreNum_;
    hwInfo.ubSize = ubSize_;
    commonTiling.InitializationVars(context_, &hwInfo);
    return commonTiling.DoOpTiling(context_, GetTilingKey());
}

uint64_t MaxPoolV3GradNCHWTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_NCHW_SMALL_KERNEL, TPL_NCHW_FORMAT, TPL_INT32,
                              static_cast<uint64_t>(commonTiling.GetSplitData().isCheckRange));
}

ge::graphStatus MaxPoolV3GradNCHWTiling::GetWorkspaceSize()
{
    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradNCHWTiling::PostTiling()
{
    // commonTiling 内部按传入的 key 写 tilingData；最终 key 依赖 tiling 结束后的 isCheckRange，
    // 这里用最终值回填，避免 tilingData->tilingKey 与框架 SetTilingKey 不一致。
    auto* tilingData = context_->GetTilingData<
        MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData>();
    if (tilingData != nullptr) {
        tilingData->tilingKey = static_cast<int64_t>(GetTilingKey());
    }
    return commonTiling.PostTiling(context_);
}

REGISTER_TILING_TEMPLATE("MaxPoolV3Grad", MaxPoolV3GradNCHWTiling, 0);

} // namespace optiling

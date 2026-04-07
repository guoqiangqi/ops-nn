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
 * \brief NHWC format MaxPoolGrad small kernel tiling
 */
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_tiling.h"

namespace optiling {
static constexpr int64_t KSIZE_THRESHOLD = 4096;

bool MaxPoolGradNHWCSmallKernelTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NHWC) {
        OP_LOGI("IsCapable", "inputFormat error, expected NHWC");
        return false;
    }
    if (inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "hDilation:%ld, wDilation:%ld", inputData.hDilation, inputData.wDilation);
        return false;
    }
    bool ksizeCheck = inputData.hKernel * inputData.wKernel < KSIZE_THRESHOLD;
    OP_LOGI("IsCapable", "ksizeCheck:%d, hKernel:%ld, wKernel:%ld", ksizeCheck, inputData.hKernel, inputData.wKernel);
    if (!ksizeCheck) {
        return false;
    }
    nhwcCommonTiling.InitializationVars(context_, &nhwcHwInfo);
    return nhwcCommonTiling.CheckUBSize();
}

uint64_t MaxPoolGradNHWCSmallKernelTiling::GetTilingKey() const
{
    int64_t planeSize = inputData.hX * inputData.wX * inputData.cX;
    uint32_t idxDtype = planeSize <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 1;
    uint32_t isSimt = 0;
    uint32_t isCheckRange = nhwcCommonTiling.GetSplitData().isCheckRange;
    uint32_t isBiggerThanInt32 = IsGreaterThanInt32MaxNHWC(inputData) ? 1 : 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, isBiggerThanInt32);
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::DoOpTiling()
{
    nhwcCommonTiling.InitializationVars(context_, &nhwcHwInfo);
    return nhwcCommonTiling.DoOpTiling(context_, GetTilingKey());
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::PostTiling()
{
    return nhwcCommonTiling.PostTiling(context_);
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::GetShapeAttrsInfo()
{
    auto ret = MaxPoolGradTilingBase::GetShapeAttrsInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    if (inputData.inputFormat != ge::Format::FORMAT_NHWC) {
        OP_LOGI("GetShapeAttrsInfo", "inputFormat error, expected NHWC");
        return ge::GRAPH_PARAM_INVALID;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPoolGradWithArgmaxCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        nhwcHwInfo.coreNum = compileInfoPtr->coreNum;
        nhwcHwInfo.ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        nhwcHwInfo.coreNum = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        nhwcHwInfo.ubSize = static_cast<int64_t>(ubSizePlatform);
    }

    OP_CHECK_IF(nhwcHwInfo.coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    coreNum_ = nhwcHwInfo.coreNum;
    ubSize_ = nhwcHwInfo.ubSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::GetWorkspaceSize()
{
    size_t* workspaceSize = context_->GetWorkspaceSizes(1);
    workspaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCSmallKernelTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNHWCSmallKernelTiling, 11);

} // namespace optiling

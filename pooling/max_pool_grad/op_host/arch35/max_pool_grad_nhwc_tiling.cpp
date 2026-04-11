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
 * \file max_pool_grad_nhwc_tiling.cpp
 * \brief NHWC format MaxPoolGrad tiling
 */
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_tiling.h"

using namespace PoolGradNameSpace;

namespace optiling {

static constexpr int64_t KSIZE_THRESHOLD = 4096;

bool MaxPoolGradNHWCTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NHWC) {
        OP_LOGI("IsCapable", "inputFormat error, expected NHWC");
        return false;
    }
    if (inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "hDilation:%ld, wDilation:%ld", inputData.hDilation, inputData.wDilation);
        return false;
    }

    base->InitializationVars(context_, ubSize_, coreNum_);

    bool ksizeCheck = true;
    if (base->GetBaseData().hProBatchSize == 1 && base->GetBaseData().wProBatchSize == 1) {
        ksizeCheck = inputData.hKernel * inputData.wKernel < KSIZE_THRESHOLD;
    }
    // Minimum UB check: highAxisInner=1, hOutputInner=1, wOutputInner=min(wX, proDataNumInOneBeatT2)
    base->GetSplitData().highAxisInner = 1;
    base->GetSplitData().hOutputInner = 1;
    base->GetSplitData().wOutputInner = std::min(inputData.wX, base->GetBaseData().proDataNumInOneBeatT2);
    base->DoBufferCalculate();
    OP_LOGI(
        "IsCapable", "ksizeCheck:%d, totalBufferSize:%ld, availableUb:%ld", ksizeCheck,
        base->GetSplitData().totalBufferSize, base->GetBaseData().availableUb);
    return ksizeCheck && base->GetSplitData().totalBufferSize <= base->GetBaseData().availableUb;
}

uint64_t MaxPoolGradNHWCTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 1;
    uint32_t isSimt = 0;
    uint32_t isBigKernel = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, base->GetSplitData().isCheckRange, isBigKernel, 0);
}

ge::graphStatus MaxPoolGradNHWCTiling::DoOpTiling()
{
    return base->DoOpTiling(context_);
}

ge::graphStatus MaxPoolGradNHWCTiling::PostTiling()
{
    return base->PostTiling(context_, GetTilingKey());
}

ge::graphStatus MaxPoolGradNHWCTiling::GetShapeAttrsInfo()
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

ge::graphStatus MaxPoolGradNHWCTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPoolGradWithArgmaxCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<int64_t>(ubSizePlatform);
    }

    OP_CHECK_IF(coreNum_ == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCTiling::GetWorkspaceSize()
{
    size_t* workspaceSize = context_->GetWorkspaceSizes(1);
    workspaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNHWCTiling, 10);

} // namespace optiling
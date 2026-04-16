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
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESVERVED_SIZE = 2048;
static constexpr int64_t EXTRA_BUFFER_SIZE = 256;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t KERNEL_OFFSET = 1;
static constexpr int64_t CACHE_LINE_SIZE = 128;
static constexpr int64_t PADDING_ATTR_INDEX = 2;


void MaxPoolGradNHWCTilingHelper::DoBufferCalculate()
{
    // The calculation only involves inner.
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - KERNEL_OFFSET, inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - KERNEL_OFFSET, inputData->wStride);

    int64_t inputPlaneSizeHW = hInputInner * wInputInner;
    int64_t outputPlaneSizeHW = splitData.hOutputInner * splitData.wOutputInner;
    int64_t cOutputAligned = Ops::Base::CeilAlign(splitData.cOutputInner, baseData.maxDataNumInOneBlock);
    int64_t ncPlaneAlignedSize = cOutputAligned * splitData.nOutputInner;

    splitData.inputBufferSize = ncPlaneAlignedSize *
        (splitData.hOutputInner + (inputData->hKernel - KERNEL_OFFSET) * DOUBLE) *
        (splitData.wOutputInner + (inputData->wKernel - KERNEL_OFFSET) * DOUBLE) * baseData.inputBytes;
    splitData.gradBufferSize = ncPlaneAlignedSize * inputPlaneSizeHW * baseData.inputBytes + EXTRA_BUFFER_SIZE;
    splitData.argmaxBufferSize = ncPlaneAlignedSize * inputPlaneSizeHW * baseData.indexBytes + EXTRA_BUFFER_SIZE;
    splitData.outputBufferSize = ncPlaneAlignedSize * outputPlaneSizeHW * FLOAT32_SIZE;

    int64_t tmpTotalBufferSize = splitData.inputBufferSize + splitData.outputBufferSize + splitData.gradBufferSize + splitData.argmaxBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
    std::cout << "wsunmoon line54" << std::endl;
    PrintSplitData();
    OP_LOGD("MaxPoolGrad", "MaxPoolGrad::DoBufferCalculate() %d %d %d %d", 
        inputData->hKernel, inputData->hStride, inputData->wKernel, inputData->wStride);
}

void MaxPoolGradNHWCTilingHelper::PrintSplitData() const
{
    std::ostringstream info;
    info << "splitData.isCheckRange: " << splitData.isCheckRange << std::endl;

    info << "splitData.nOutputInner: " << splitData.nOutputInner << std::endl;
    info << "splitData.nOutputTail: " << splitData.nOutputTail << std::endl;
    info << "splitData.nOutputOuter: " << splitData.nOutputOuter << std::endl;

    info << "splitData.hOutputInner: " << splitData.hOutputInner << std::endl;
    info << "splitData.hOutputTail: " << splitData.hOutputTail << std::endl;
    info << "splitData.hOutputOuter: " << splitData.hOutputOuter << std::endl;

    info << "splitData.wOutputInner: " << splitData.wOutputInner << std::endl;
    info << "splitData.wOutputTail: " << splitData.wOutputTail << std::endl;
    info << "splitData.wOutputOuter: " << splitData.wOutputOuter << std::endl;

    info << "splitData.cOutputInner: " << splitData.cOutputInner << std::endl;
    info << "splitData.cOutputTail: " << splitData.cOutputTail << std::endl;
    info << "splitData.cOutputOuter: " << splitData.cOutputOuter << std::endl;

    info << "splitData.normalCoreProcessNum: " << splitData.normalCoreProcessNum << std::endl;
    info << "splitData.tailCoreProcessNum: " << splitData.tailCoreProcessNum << std::endl;
    info << "splitData.usedCoreNum: " << splitData.usedCoreNum << std::endl;
    info << "splitData.totalBaseBlockNum: " << splitData.totalBaseBlockNum << std::endl;

    info << "splitData.inputBufferSize: " << splitData.inputBufferSize << std::endl;
    info << "splitData.outputBufferSize: " << splitData.outputBufferSize << std::endl;
    info << "splitData.gradBufferSize: " << splitData.gradBufferSize << std::endl;
    info << "splitData.argmaxBufferSize: " << splitData.argmaxBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("MaxPoolGradWithArgmaxNHWCCommon", "%s", info.str().c_str());
}

void MaxPoolGradNHWCTilingHelper::InitializationVars(
    gert::TilingContext* context_, MaxPoolGradWithArgmaxHardwareInfo* hardwareData)
{
    OP_LOGD("MaxPoolGrad", "MaxPoolGrad::InitializationVars()");
    std::cout << "wsunmoon line98" << std::endl;
    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData->inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.indexBytes = inputData->indexDtype == ge::DT_INT32 ? INT32_SIZE : INT64_SIZE;
    baseData.availableUb = hardwareData->ubSize - UB_RESVERVED_SIZE;
    baseData.totalCoreNum = hardwareData->coreNum;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes;
    int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes;

    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2);

    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;
    baseData.moveDataNumCacheLineT2 = CACHE_LINE_SIZE / baseData.indexBytes;

    baseData.isPad = 0;
    auto attrs = context_->GetAttrs();
    const char* padMode = attrs->GetAttrPointer<char>(PADDING_ATTR_INDEX);
    std::string padModeStr = padMode;
    if (padModeStr == "VALID") {
        inputData->hPad = 0;
        inputData->wPad = 0;
    } else if (padModeStr == "SAME") {
        int64_t hPadNeed = std::max(int64_t{0}, (inputData->hGrad - 1) * inputData->hStride +
                                                inputData->hKernel - inputData->hX);
        inputData->hPad = hPadNeed / DOUBLE;
        int64_t wPadNeed = std::max(int64_t{0}, (inputData->wGrad - 1) * inputData->wStride +
                                                inputData->wKernel - inputData->wX);
        inputData->wPad = wPadNeed / DOUBLE;
    }

    if (inputData->hPad != 0 || inputData->wPad != 0) {
        baseData.isPad = 1;
    }

    baseData.hProBatchSize = 1;
    if (inputData->hKernel > inputData->hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData->hKernel, inputData->hStride);
    }

    baseData.wProBatchSize = 1;
    if (inputData->wKernel > inputData->wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData->wKernel, inputData->wStride);
    }

    baseData.isOverlap = 0;
    if (baseData.wProBatchSize != 1 || baseData.hProBatchSize != 1) {
        baseData.isOverlap = 1;
    }
}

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
    nhwcCommonTiling.InitializationVars(context_, &nhwcHwInfo);
    return nhwcCommonTiling.CheckUBSize();
}

uint64_t MaxPoolGradNHWCTiling::GetTilingKey() const
{
    int64_t planeSize = inputData.hX * inputData.wX * inputData.cX;
    uint32_t idxDtype = planeSize <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 1;
    uint32_t isSimt = 0;
    uint32_t isCheckRange = nhwcCommonTiling.GetSplitData().isCheckRange;
    uint32_t isBiggerThanInt32 = IsGreaterThanInt32MaxNHWC(inputData) ? 1 : 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, isBiggerThanInt32, 0);
}

ge::graphStatus MaxPoolGradNHWCTiling::DoOpTiling()
{
    nhwcCommonTiling.InitializationVars(context_, &nhwcHwInfo);
    return nhwcCommonTiling.DoOpTiling(context_, GetTilingKey());
}

ge::graphStatus MaxPoolGradNHWCTiling::PostTiling()
{
    return nhwcCommonTiling.PostTiling(context_);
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

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNHWCTiling, 11);

} // namespace optiling

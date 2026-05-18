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
 * \file adaptive_avg_pool2d_grad_base_tiling.cpp
 * \brief
 */
#include "adaptive_avg_pool2d_grad_base_tiling.h"
#include "error_util.h"
#include "op_host/tiling_util.h"

namespace optiling {
constexpr size_t CHW_DIM_NUM = 3U;
constexpr uint64_t GRAD_INDEX = 0;
constexpr uint64_t X_INDEX = 1;
constexpr size_t DATA_FORMAT_ATTR_INDEX = 0U;
constexpr uint64_t NCHW_DIM_NUM = 4;
constexpr size_t NC_DIM_NUM = 2;
constexpr size_t C_DIM_OFFSET = 3; // pos = dim - offset
constexpr size_t H_DIM_OFFSET = 2;
constexpr size_t W_DIM_OFFSET = 1;
constexpr int64_t WS_SYS_SIZE = 16 * 1024 * 1024;
constexpr int64_t MAX_INT32 = 2147483647;

bool AdaptiveAvgPool2dGradTilingBase::CheckInputShape()
{
    const gert::StorageShape* gradShape = context_->GetInputShape(GRAD_INDEX);
    const gert::StorageShape* xShape = context_->GetInputShape(X_INDEX);

    size_t gradDimNum = gradShape->GetStorageShape().GetDimNum();
    size_t xDimNum = xShape->GetStorageShape().GetDimNum();

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* data_format = attrs->GetAttrPointer<char>(DATA_FORMAT_ATTR_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, data_format);
    std::string data_formatStr = data_format;

    // data_format should be NCHW or NHWC or CHW or HWC
    OP_CHECK_IF(
        !(data_formatStr == "NCHW" || data_formatStr == "NHWC" || data_formatStr == "CHW" || data_formatStr == "HWC"),
        OP_LOGE(
            context_->GetNodeName(), "ATTR data_format is %s ,expect [NCHW] or [NHWC] or [CHW] or [HWC].", data_format),
        return false);

    // xDimNum should be 4 or 3, and gradDimNum should be the same rank as xDimNum.
    OP_CHECK_IF(
        ((xDimNum != NCHW_DIM_NUM) || (gradDimNum != NCHW_DIM_NUM)) &&
            ((xDimNum != CHW_DIM_NUM) || (gradDimNum != CHW_DIM_NUM)),
        OP_LOGE(
            context_->GetNodeName(), "Input dim num should equal = %lu or %lu, actual is xDim: %lu, gradDim: %lu",
            NCHW_DIM_NUM, CHW_DIM_NUM, xDimNum, gradDimNum),
        return false);

    for (uint32_t i = 0; i < xDimNum; i++) {
        OP_CHECK_IF(
            xShape->GetStorageShape().GetDim(i) == 0, OP_LOGE(context_->GetNodeName(), "Input x shape can not be 0."),
            return false);
    }

    for (uint32_t i = 0; i < gradDimNum; i++) {
        OP_CHECK_IF(
            gradShape->GetStorageShape().GetDim(i) == 0,
            OP_LOGE(context_->GetNodeName(), "Input grad shape can not be 0."), return false);
    }

    uint32_t cPosIdx = 0;
    if (data_formatStr == "NCHW" || data_formatStr == "CHW") {
        cPosIdx = static_cast<uint32_t>(xDimNum - C_DIM_OFFSET);
    } else {
        cPosIdx = static_cast<uint32_t>(xDimNum - W_DIM_OFFSET);
    }

    uint64_t xNDim = (xDimNum == CHW_DIM_NUM) ? 1 : xShape->GetStorageShape().GetDim(0);
    uint64_t gradNDim = (gradDimNum == CHW_DIM_NUM) ? 1 : gradShape->GetStorageShape().GetDim(0);
    uint64_t xCDim = xShape->GetStorageShape().GetDim(cPosIdx);
    uint64_t gradCDim = gradShape->GetStorageShape().GetDim(cPosIdx);

    OP_CHECK_IF(
        (xNDim != gradNDim) || (xCDim != gradCDim),
        OP_LOGE(
            context_->GetNodeName(), "Input N,C dim check invalid, grad(%lu,%lu), x(%lu,%lu), not equal.", gradNDim,
            gradCDim, xNDim, xCDim),
        return false);

    return true;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::CheckInputDtype()
{
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(GRAD_INDEX));
    auto gradDataType = context_->GetInputDesc(GRAD_INDEX)->GetDataType();
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(X_INDEX));
    auto xDataType = context_->GetInputDesc(X_INDEX)->GetDataType();

    OP_CHECK_IF(
        (gradDataType != ge::DT_FLOAT) && (gradDataType != ge::DT_FLOAT16) && (gradDataType != ge::DT_BF16),
        OP_LOGE(context_->GetNodeName(), "Grad data type invalid, input data type should be fp32/fp16/bf16."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (xDataType != ge::DT_FLOAT) && (xDataType != ge::DT_FLOAT16) && (xDataType != ge::DT_BF16),
        OP_LOGE(context_->GetNodeName(), "X data type invalid, input data type should be fp32/fp16/bf16."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        gradDataType != xDataType, OP_LOGE(context_->GetNodeName(), "Grad and X data type should be same."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::SetInputParams()
{
    const gert::Shape gradShape = context_->GetInputShape(GRAD_INDEX)->GetStorageShape();
    const gert::Shape xShape = context_->GetInputShape(X_INDEX)->GetStorageShape();
    auto xDimNum = xShape.GetDimNum();
    auto gradDimNum = gradShape.GetDimNum();

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* data_format = attrs->GetAttrPointer<char>(DATA_FORMAT_ATTR_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, data_format);
    std::string data_formatStr = data_format;

    uint32_t hPosIdx = 0;
    uint32_t wPosIdx = 0;
    uint32_t cPosIdx = 0;

    if (data_formatStr == "NCHW" || data_formatStr == "CHW") {
        cPosIdx = static_cast<uint32_t>(xDimNum - C_DIM_OFFSET);
        hPosIdx = static_cast<uint32_t>(xDimNum - H_DIM_OFFSET);
        wPosIdx = static_cast<uint32_t>(xDimNum - W_DIM_OFFSET);
    } else {
        cPosIdx = static_cast<uint32_t>(xDimNum - W_DIM_OFFSET);
        hPosIdx = static_cast<uint32_t>(xDimNum - 1);
        wPosIdx = static_cast<uint32_t>(xDimNum - H_DIM_OFFSET);
    }

    inputData_.nX = (xDimNum == CHW_DIM_NUM) ? 1 : xShape.GetDim(0);
    inputData_.cX = xShape.GetDim(cPosIdx);
    inputData_.hX = xShape.GetDim(hPosIdx);
    inputData_.wX = xShape.GetDim(wPosIdx);

    inputData_.nGrad = (gradDimNum == CHW_DIM_NUM) ? 1 : gradShape.GetDim(0);
    inputData_.cGrad = gradShape.GetDim(cPosIdx);
    inputData_.hGrad = gradShape.GetDim(hPosIdx);
    inputData_.wGrad = gradShape.GetDim(wPosIdx);

    inputData_.gradShapeSize = gradShape.GetShapeSize();
    inputData_.inputDtype = context_->GetInputDesc(GRAD_INDEX)->GetDataType();
    inputData_.isInt32Meet = IsGreaterThanInt32Max();

    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool2dGradTilingBase::SetOtherInputParams()
{
    inputData_.inputDtype = context_->GetInputDesc(X_INDEX)->GetDataType();
    inputData_.isInt32Meet = IsGreaterThanInt32Max() ? 0 : 1;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::GetShapeAttrsInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);

    OP_LOGD(context_->GetNodeName(), "Enter AdaptiveAvgPool2dGradTilingBase GetShapeAttrsInfo.");

    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != CheckInputDtype(), OP_LOGE(context_->GetNodeName(), "The input dtype is invalid."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        !CheckInputShape(), OP_LOGE(context_->GetNodeName(), "The input relationship is invalid."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        ge::GRAPH_SUCCESS != SetInputParams(), OP_LOGE(context_->GetNodeName(), "Set input shape failed."),
        return ge::GRAPH_FAILED);

    SetOtherInputParams();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        coreNum_ <= 0,
        OP_LOGE(
            context_->GetNodeName(),
            "coreNum and ubSize should not be samller than 0, but got coreNum [%ld], please check.", coreNum_),
        return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    ubSize_ = ubSizePlatForm;
    OP_CHECK_IF(
        ubSize_ <= 0,
        OP_LOGE(
            context_->GetNodeName(),
            "coreNum and ubSize should not be samller than 0, but got ubSize [%ld], please check.", ubSize_),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool AdaptiveAvgPool2dGradTilingBase::IsCapable() { return true; }

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::DoLibApiTiling()
{
    size_t sysWorkspacesSize = WS_SYS_SIZE;
    size_t workspacesSize = sysWorkspacesSize + sysWorkspacesSize;

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspacesSize;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AdaptiveAvgPool2dGradTilingBase::PostTiling() { return ge::GRAPH_SUCCESS; }

uint64_t AdaptiveAvgPool2dGradTilingBase::GetTilingKey() const { return 0; }

bool AdaptiveAvgPool2dGradTilingBase::IsGreaterThanInt32Max()
{
    int64_t totalSize = inputData_.nX * inputData_.cX * inputData_.hX * inputData_.wX;
    return totalSize > MAX_INT32;
}

} // namespace optiling
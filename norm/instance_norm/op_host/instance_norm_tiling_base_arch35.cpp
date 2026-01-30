/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_v3_tiling_arch35.cpp
 * \brief
 */
#include <vector>
#include <algorithm>
#include "instance_norm_tiling.h"

using namespace ge;

namespace {
constexpr int64_t NCHW_DIM_NUM = 4;
constexpr int64_t NCDHW_DIM_NUM = 5;
constexpr int64_t NHWC_DIM_NUM = 4;
constexpr int64_t NDHWC_DIM_NUM = 5;

constexpr float DEFAULT_EPSILON = 1e-5;

constexpr int64_t DIM_0 = 0;
constexpr int64_t DIM_1 = 1;
constexpr int64_t DIM_2 = 2;
constexpr int64_t DIM_3 = 3;
constexpr int64_t DIM_4 = 4;

constexpr uint32_t MINIMAL_WORKSPACE = 16 * 1024 * 1024;
constexpr int64_t INPUT_NUM = 3;

const std::vector<ge::DataType> DTYPE_LIST = {ge::DataType::DT_FLOAT16, ge::DataType::DT_BF16, ge::DataType::DT_FLOAT};
} // namespace

namespace optiling {
ge::graphStatus InstanceNormRegbaseTilingBase::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    auto compileInfoPtr = reinterpret_cast<const InstanceNormCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_IF(
        compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"), return ge::GRAPH_FAILED);
    vl = compileInfoPtr->vectorLength / sizeof(float);
    blockSize = compileInfoPtr->blockSize;
    vectorLength = compileInfoPtr->vectorLength;

    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        aicoreParams_.blockDim = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatForm;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
        aicoreParams_.ubSize = ubSizePlatForm;
    } else {
        aicoreParams_.blockDim = compileInfoPtr->coreNum;
        aicoreParams_.ubSize = compileInfoPtr->ubSize;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormRegbaseTilingBase::GetShapeAttrsInfo()
{
    if (context_ == nullptr) {
        OP_LOGE("InstanceNorm", "TilingContext is nullptr.");
        return ge::GRAPH_FAILED;
    }

    // 获取attr
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const float* epsilonPtr = attrs->GetFloat(1);
    epsilon = (epsilonPtr == nullptr) ? DEFAULT_EPSILON : *epsilonPtr;

    // 问：这里是否需要获取Attr0里的format，Attr里的format到底有没有用？因为下面有Desc

    // 获取输入shape
    auto xShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = xShape->GetStorageShape();
    if (CheckShapeAllPositive(xStorageShape) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "Not supported shape info.");
        return ge::GRAPH_FAILED;
    }
    auto xDesc = context_->GetInputDesc(0);
    auto gammaDesc = context_->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaDesc);
    dataType = xDesc->GetDataType();
    gammaDataType = gammaDesc->GetDataType();
    format = xDesc->GetFormat().GetStorageFormat();
    if (format == FORMAT_NCHW) {
        OP_CHECK_IF(
            xStorageShape.GetDimNum() != NCHW_DIM_NUM,
            OP_LOGE(context_->GetNodeName(), "Dims should be 4 with NCHW format."), return ge::GRAPH_FAILED);
        a1 = xStorageShape.GetDim(DIM_0) * xStorageShape.GetDim(DIM_1);
        r = xStorageShape.GetDim(DIM_2) * xStorageShape.GetDim(DIM_3);
        a0 = 0;
    } else if (format == FORMAT_NCDHW) {
        OP_CHECK_IF(
            xStorageShape.GetDimNum() != NCDHW_DIM_NUM,
            OP_LOGE(context_->GetNodeName(), "Dims should be 5 with NCDHW format."), return ge::GRAPH_FAILED);
        a1 = xStorageShape.GetDim(DIM_0) * xStorageShape.GetDim(DIM_1);
        r = xStorageShape.GetDim(DIM_2) * xStorageShape.GetDim(DIM_3) * xStorageShape.GetDim(DIM_4);
        a0 = 0;
    } else if (format == FORMAT_NHWC) {
        OP_CHECK_IF(
            xStorageShape.GetDimNum() != NHWC_DIM_NUM,
            OP_LOGE(context_->GetNodeName(), "Dims should be 4 with NHWC format."), return ge::GRAPH_FAILED);
        a1 = xStorageShape.GetDim(DIM_0);
        r = xStorageShape.GetDim(DIM_1) * xStorageShape.GetDim(DIM_2);
        a0 = xStorageShape.GetDim(DIM_3);
    } else if (format == FORMAT_NDHWC) {
        OP_CHECK_IF(
            xStorageShape.GetDimNum() != NDHWC_DIM_NUM,
            OP_LOGE(context_->GetNodeName(), "Dims should be 5 with NDHWC format."), return ge::GRAPH_FAILED);
        a1 = xStorageShape.GetDim(DIM_0);
        r = xStorageShape.GetDim(DIM_1) * xStorageShape.GetDim(DIM_2) * xStorageShape.GetDim(DIM_3);
        a0 = xStorageShape.GetDim(DIM_4);
    } else {
        OP_LOGE(context_->GetNodeName(), "Not supported format.");
        return ge::GRAPH_FAILED;
    }

    if (CheckInputValid() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "Not supported input info.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 问：为何check的时候判断维度数为1呢？
ge::graphStatus InstanceNormRegbaseTilingBase::CheckOneInputShape(int64_t idx)
{
    auto xShape = context_->GetInputShape(idx);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = xShape->GetStorageShape();
    OP_CHECK_IF(
        xStorageShape.GetDimNum() != 1, OP_LOGE(context_->GetNodeName(), "Dims of input %ld should be 1.", idx),
        return ge::GRAPH_FAILED);
    int64_t actualA = xStorageShape.GetDim(DIM_0);
    OP_CHECK_IF(
        a1 != actualA,
        OP_LOGE(context_->GetNodeName(), "Shape of input %ld expect %ld, but actual %ld.", idx, a1, actualA),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormRegbaseTilingBase::CheckInputValid()
{
    for (int64_t i = 1; i < INPUT_NUM; i++) {
        if (CheckOneInputShape(i) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    OP_CHECK_IF(
        std::find(DTYPE_LIST.begin(), DTYPE_LIST.end(), dataType) == DTYPE_LIST.end(),
        OP_LOGE(context_->GetNodeName(), "Unsupported dtype %d for input 0.", static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);
    std::vector<ge::DataType> otherInputDtype = {dataType, dataType};
    for (int64_t i = 1; i < INPUT_NUM; i++) {
        auto xDesc = context_->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
        ge::DataType subDataType = xDesc->GetDataType();
        OP_CHECK_IF(
            // 支持gamma和x的混合数据类型
            (subDataType != otherInputDtype[i - 1]) && (subDataType != ge::DT_FLOAT),
            OP_LOGE(
                context_->GetNodeName(), "Dtype of input %ld expect %d, but actual %d.", i,
                static_cast<int32_t>(otherInputDtype[i - 1]), static_cast<int32_t>(subDataType)),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormRegbaseTilingBase::CheckShapeAllPositive(gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        OP_CHECK_IF(
            shape.GetDim(i) <= 0,
            OP_LOGE(
                context_->GetNodeName(), "Dim %lu of input expect be positive, but actual %ld.", i, shape.GetDim(i)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormRegbaseTilingBase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormRegbaseTilingBase::GetWorkspaceSize()
{
    // 计算workspace大小
    workspaceSize_ = MINIMAL_WORKSPACE;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
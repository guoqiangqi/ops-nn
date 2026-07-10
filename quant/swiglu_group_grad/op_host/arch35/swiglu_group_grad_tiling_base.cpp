/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_grad_tiling_base.cpp
 * \brief SwigluGroupGrad shared tiling validation (arch35, Ascend950)
 */

#include "swiglu_group_grad_tiling_base.h"
#include <string>
#include <graph/utils/type_utils.h>

namespace optiling {

ge::graphStatus GetSwigluGroupGradPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = ubSizePlatform;
    } else {
        auto compileInfoPtr = context->GetCompileInfo<SwigluGroupGradCompileInfo>();
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context->GetNodeName(), "compileInfoPtr is null"),
                    return ge::GRAPH_FAILED);
        coreNum = static_cast<int64_t>(compileInfoPtr->coreNum);
        ubSize = compileInfoPtr->ubSize;
    }

    OP_CHECK_IF(coreNum == 0, OP_LOGE(context->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalcDtype(gert::TilingContext* context, SwigluGroupGradInputInfo& inputData)
{
    auto inputDesc = context->GetInputDesc(GRAD_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    inputData.gradYDtype = inputDesc->GetDataType();

    if (inputData.gradYDtype != ge::DT_BF16 && inputData.gradYDtype != ge::DT_FLOAT16 &&
        inputData.gradYDtype != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "grad_y dtype[%s] not supported",
                ge::TypeUtils::DataTypeToSerialString(inputData.gradYDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckShape(gert::TilingContext* context, SwigluGroupGradInputInfo& inputData)
{
    auto gradYStorageShape = context->GetInputShape(GRAD_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradYStorageShape);
    const gert::Shape& gradYShape = gradYStorageShape->GetStorageShape();

    OP_CHECK_IF(gradYShape.GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "grad_y must be 2D (T, H), got %ld dims.", gradYShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    inputData.totalRows = gradYShape.GetDim(0);
    inputData.H = gradYShape.GetDim(1);

    auto xStorageShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    const gert::Shape& xShape = xStorageShape->GetStorageShape();

    OP_CHECK_IF(xShape.GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "x must be 2D (T, 2H), got %ld dims.", xShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    inputData.dim2H = xShape.GetDim(1);

    OP_CHECK_IF(
        xShape.GetDim(0) != inputData.totalRows,
        OP_LOGE(context->GetNodeName(), "x.shape[0]=%ld != grad_y.shape[0]=%ld", xShape.GetDim(0), inputData.totalRows),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputData.dim2H != inputData.H * 2,
                OP_LOGE(context->GetNodeName(), "x.shape[1]=%ld != 2*H=%ld", inputData.dim2H, inputData.H * 2),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputData.H <= 0, OP_LOGE(context->GetNodeName(), "H=%ld must be > 0", inputData.H),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseOptionalInputs(gert::TilingContext* context, SwigluGroupGradInputInfo& inputData)
{
    inputData.isWeight = 0;
    inputData.isYOrigin = 0;
    inputData.isGroupIndex = 0;
    inputData.groupIndexG = 0;

    auto weightShapePtr = context->GetOptionalInputShape(WEIGHT_INDEX);
    auto yOriginShapePtr = context->GetOptionalInputShape(YORIGIN_INDEX);
    auto groupIndexShapePtr = context->GetOptionalInputShape(GROUP_INDEX_INDEX);

    const bool hasWeight = weightShapePtr != nullptr && weightShapePtr->GetStorageShape().GetDimNum() > 0;
    const bool hasYOrigin = yOriginShapePtr != nullptr && yOriginShapePtr->GetStorageShape().GetDimNum() > 0;
    const bool hasGroupIndex = groupIndexShapePtr != nullptr && groupIndexShapePtr->GetStorageShape().GetDimNum() > 0;

    OP_CHECK_IF(hasWeight != hasYOrigin,
                OP_LOGE(context->GetNodeName(), "weight and y_origin must be provided together"),
                return ge::GRAPH_FAILED);

    inputData.isWeight = hasWeight ? 1 : 0;
    inputData.isYOrigin = hasYOrigin ? 1 : 0;
    inputData.isGroupIndex = hasGroupIndex ? 1 : 0;

    if (hasWeight) {
        const gert::Shape& weightShape = weightShapePtr->GetStorageShape();
        OP_CHECK_IF(
            weightShape.GetDimNum() != 2 || weightShape.GetDim(0) != inputData.totalRows || weightShape.GetDim(1) != 1,
            OP_LOGE(context->GetNodeName(), "weight must have shape [T, 1]"), return ge::GRAPH_FAILED);
        auto gradWeightOut = context->GetOutputShape(1);
        OP_CHECK_IF(gradWeightOut == nullptr,
                    OP_LOGE(context->GetNodeName(), "grad_weight must be non-null when weight is present"),
                    return ge::GRAPH_FAILED);
    }

    if (hasYOrigin) {
        const gert::Shape& yOriginShape = yOriginShapePtr->GetStorageShape();
        OP_CHECK_IF(yOriginShape.GetDimNum() != 2 || yOriginShape.GetDim(0) != inputData.totalRows ||
                        yOriginShape.GetDim(1) != inputData.H,
                    OP_LOGE(context->GetNodeName(), "y_origin must have shape [T, H]"), return ge::GRAPH_FAILED);
    }

    if (hasGroupIndex) {
        const gert::Shape& groupIndexShape = groupIndexShapePtr->GetStorageShape();
        OP_CHECK_IF(
            groupIndexShape.GetDimNum() != 1 || groupIndexShape.GetDim(0) < 1,
            OP_LOGE(context->GetNodeName(), "group_index must be 1D, got %ld dims.", groupIndexShape.GetDimNum()),
            return ge::GRAPH_FAILED);
        inputData.groupIndexG = groupIndexShape.GetDim(0);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseAttrs(gert::TilingContext* context, SwigluGroupGradInputInfo& inputData)
{
    inputData.hasClamp = 0;
    inputData.clampLimit = 0.0f;

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* clampLimitAttr = attrs->GetAttrPointer<float>(CLAMPLIMIT_ATTR_INDEX);

    if (clampLimitAttr != nullptr) {
        OP_CHECK_IF(*clampLimitAttr < 0.0f,
                    OP_LOGE(context->GetNodeName(), "clamp_limit must be greater than or equal to 0, but got %f",
                            *clampLimitAttr),
                    return ge::GRAPH_FAILED);
        if (*clampLimitAttr > 0.0f) {
            inputData.hasClamp = 1;
            inputData.clampLimit = *clampLimitAttr;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetSwigluGroupGradShapeAttrsInfo(gert::TilingContext* context, SwigluGroupGradInputInfo& inputData)
{
    OP_CHECK_IF(CalcDtype(context, inputData) != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "CalcDtype failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckShape(context, inputData) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "CheckShape failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseOptionalInputs(context, inputData) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "ParseOptionalInputs failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseAttrs(context, inputData) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "ParseAttrs failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

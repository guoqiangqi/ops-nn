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
 * \file add_rms_norm_quant_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "add_rms_norm_quant_empty_shape.h"
#include <algorithm>

static constexpr int INPUT_X1_IDX = 0;
static constexpr int INPUT_SCALE2_IDX = 4;
static constexpr int INPUT_ZERO_POINTS2_IDX = 6;
static constexpr int OUTPUT_Y1_IDX = 0;
static constexpr int OUTPUT_Y2_IDX = 1;
static constexpr int OUTPUT_X_IDX = 2;
static constexpr int OUTPUT_RESOUT_IDX = 3;
static constexpr int ATTR_INDEX_OF_DST_TYPE = 3;

using namespace ge;

namespace ops {
static const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {DT_INT8, DT_HIFLOAT8, DT_FLOAT8_E5M2,
                                                                  DT_FLOAT8_E4M3FN};

static bool IsRegbaseForInfer()
{
    // Use the GE compilation target, not the current ACL device.
    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    if (fe::PlatformInfoManager::GeInstance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        return false;
    }
    const auto arch = platform_ascendc::PlatformAscendC(&platformInfo).GetCurNpuArch();
    return arch == NpuArch::DAV_3510 || arch == NpuArch::DAV_5102 || arch == NpuArch::DAV_9201 ||
           arch == NpuArch::DAV_9202;
}

static bool CheckEmptyInputDtypes(const gert::InferShapeContext* context,
                                  const AddRmsNormQuantEmpty::InputShapes& shapes)
{
    std::array<ge::DataType, 8> types;
    types.fill(ge::DT_UNDEFINED);
    for (size_t i = 0; i < shapes.size(); ++i) {
        if (shapes[i] == nullptr) {
            continue;
        }
        const auto* desc = i < 4 ? context->GetInputDesc(i) : context->GetOptionalInputDesc(i);
        if (desc == nullptr) {
            return false;
        }
        types[i] = desc->GetDataType();
    }
    const auto compatible = [](ge::DataType lhs, ge::DataType rhs) {
        return lhs == ge::DT_UNDEFINED || rhs == ge::DT_UNDEFINED || lhs == rhs;
    };
    const auto xType = types[0];
    const auto scaleType = types[3];
    if ((xType != DT_UNDEFINED && xType != DT_FLOAT && xType != DT_FLOAT16 && xType != DT_BF16) ||
        !compatible(xType, types[1]) || !compatible(xType, types[2]) || !compatible(xType, types[7]) ||
        !compatible(scaleType, types[4]) || !compatible(types[5], types[6])) {
        return false;
    }
    if (scaleType != DT_UNDEFINED && scaleType != DT_FLOAT && !compatible(xType, scaleType)) {
        return false;
    }
    for (size_t i : {5U, 6U}) {
        if (types[i] == DT_UNDEFINED || xType == DT_UNDEFINED || scaleType == DT_UNDEFINED) {
            continue;
        }
        const bool valid = xType == DT_FLOAT ? types[i] == DT_FLOAT :
                                               (scaleType == DT_FLOAT ? (types[i] == DT_FLOAT || types[i] == DT_INT32) :
                                                                        types[i] == xType);
        if (!valid) {
            return false;
        }
    }
    return true;
}

static bool CheckEmptyInputs(gert::InferShapeContext* context)
{
    AddRmsNormQuantEmpty::InputShapes shapes;
    for (size_t i = 0; i < shapes.size(); ++i) {
        shapes[i] = i < 4 ? context->GetInputShape(i) : context->GetOptionalInputShape(i);
    }
    OP_CHECK_IF(!AddRmsNormQuantEmpty::CheckInputShapes(shapes) || !CheckEmptyInputDtypes(context, shapes),
                OP_LOGE(context, "Empty inputs must satisfy the normal input shape and dtype relationships."),
                return false);
    return true;
}

static bool HasSecondQuantParam(const gert::InferShapeContext* context)
{
    const gert::Shape* scale2Shape = context->GetOptionalInputShape(INPUT_SCALE2_IDX);
    const gert::Shape* zeroPoints2Shape = context->GetOptionalInputShape(INPUT_ZERO_POINTS2_IDX);
    return (scale2Shape != nullptr && scale2Shape->GetDimNum() != 0) ||
           (zeroPoints2Shape != nullptr && zeroPoints2Shape->GetDimNum() != 0);
}

static ge::graphStatus InferShape4AddRmsNormQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormQuant");

    // get input shapes
    const gert::Shape* x1Shape = context->GetInputShape(INPUT_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const bool emptyRegbase = AddRmsNormQuantEmpty::HasZeroDim(*x1Shape) && IsRegbaseForInfer();
    if (emptyRegbase && !CheckEmptyInputs(context)) {
        return ge::GRAPH_FAILED;
    }

    // get output shapes
    gert::Shape* y1Shape = context->GetOutputShape(OUTPUT_Y1_IDX);
    gert::Shape* y2Shape = context->GetOutputShape(OUTPUT_Y2_IDX);
    gert::Shape* xShape = context->GetOutputShape(OUTPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    *y1Shape = *x1Shape;
    *xShape = *x1Shape;

    if (HasSecondQuantParam(context)) {
        *y2Shape = *x1Shape;
    } else {
        // GE skips an empty node only when every output is empty.
        *y2Shape = gert::Shape({emptyRegbase ? 0 : 1});
    }

    OP_LOGD(context, "End to do InferShape4AddRmsNormQuant");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormQuant");
    ge::DataType v2YDtype = ge::DT_INT8;
    auto* v2Attrs = context->GetAttrs();
    if (v2Attrs != nullptr) {
        const int32_t* v2DstTypePtr = v2Attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (v2DstTypePtr != nullptr) {
            int32_t v2DstDtype = *v2DstTypePtr;
            v2YDtype = static_cast<ge::DataType>(v2DstDtype);
            OP_CHECK_IF(std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), v2YDtype) == OUT_TYPE_LIST.end(),
                        OP_LOGE(context,
                                "attr dst_type only support 2(int8), 34(hifloat8), 35(float8_e5m2), 36(float8_e4m3fn)"),
                        return ge::GRAPH_FAILED);
        }
    }
    context->SetOutputDataType(OUTPUT_Y1_IDX, v2YDtype);
    context->SetOutputDataType(OUTPUT_Y2_IDX, v2YDtype);
    context->SetOutputDataType(OUTPUT_X_IDX, context->GetInputDataType(INPUT_X1_IDX));
    OP_LOGD(context, "End to do InferDataType4AddRmsNormQuant");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormQuant).InferShape(InferShape4AddRmsNormQuant).InferDataType(InferDataType4AddRmsNormQuant);

static ge::graphStatus InferShape4AddRmsNormQuantV2(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormQuantV2");

    const gert::Shape* x1Shape = context->GetInputShape(INPUT_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const bool emptyRegbase = AddRmsNormQuantEmpty::HasZeroDim(*x1Shape) && IsRegbaseForInfer();
    if (emptyRegbase && !CheckEmptyInputs(context)) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* y1Shape = context->GetOutputShape(OUTPUT_Y1_IDX);
    gert::Shape* y2Shape = context->GetOutputShape(OUTPUT_Y2_IDX);
    gert::Shape* xShape = context->GetOutputShape(OUTPUT_X_IDX);
    gert::Shape* resOutShape = context->GetOutputShape(OUTPUT_RESOUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    *y1Shape = *x1Shape;
    *xShape = *x1Shape;

    if (resOutShape != nullptr) {
        *resOutShape = *x1Shape;
    }

    if (HasSecondQuantParam(context)) {
        *y2Shape = *x1Shape;
    } else {
        *y2Shape = gert::Shape({emptyRegbase ? 0 : 1});
    }

    OP_LOGD(context, "End to do InferShape4AddRmsNormQuantV2");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormQuantV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormQuantV2");
    ge::DataType yDtype = ge::DT_INT8;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* pDstDtype = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (pDstDtype != nullptr) {
            int32_t dstDtype = *pDstDtype;
            yDtype = static_cast<ge::DataType>(dstDtype);
            OP_CHECK_IF(std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                        OP_LOGE(context,
                                "attr dst_type only support 2(int8), 34(hifloat8), 35(float8_e5m2), 36(float8_e4m3fn)"),
                        return ge::GRAPH_FAILED);
        }
    }
    context->SetOutputDataType(OUTPUT_Y1_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_Y2_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_X_IDX, context->GetInputDataType(INPUT_X1_IDX));
    context->SetOutputDataType(OUTPUT_RESOUT_IDX, context->GetInputDataType(INPUT_X1_IDX));
    OP_LOGD(context, "End to do InferDataType4AddRmsNormQuantV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormQuantV2)
    .InferShape(InferShape4AddRmsNormQuantV2)
    .InferDataType(InferDataType4AddRmsNormQuantV2);
} // namespace ops

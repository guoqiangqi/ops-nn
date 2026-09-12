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
 * \file swiglu_group_dual_quant_backward_infershape.cpp
 * \brief SwiGLU Group Dynamic Quant Backward shape inference
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"

using namespace ge;

namespace {
constexpr size_t INPUT_GRAD_Y = 0;
constexpr size_t INPUT_X = 1;
constexpr size_t INPUT_WEIGHT = 2;
constexpr size_t INPUT_Y_ORIGIN = 3;
constexpr size_t INPUT_GROUP_INDEX = 4;
constexpr size_t OUTPUT_GRAD_X = 0;
constexpr size_t OUTPUT_GRAD_WEIGHT = 1;
constexpr size_t OUTPUT_Y1 = 2;
constexpr size_t OUTPUT_SCALE1 = 3;
constexpr size_t OUTPUT_Y2 = 4;
constexpr size_t OUTPUT_SCALE2 = 5;
constexpr size_t ATTR_DIM = 1;
constexpr size_t ATTR_QUANT_MODE = 5;
constexpr size_t ATTR_DST_TYPE = 6;
constexpr int64_t QUANT_NONE = -1;
constexpr int64_t QUANT_DUAL_AXIS_MX = 5;
constexpr int64_t FP8_E5M2 = 35;
constexpr int64_t FP8_E4M3FN = 36;
constexpr int64_t UNKNOWN_SHAPE_DIM = -1;
constexpr int64_t SPLIT_NUM = 2;

void SetEmpty(gert::Shape* shape)
{
    shape->SetDimNum(1);
    shape->SetDim(0, 0);
}
} // namespace

namespace ops {

static ge::graphStatus CheckGradYAndXShape(const gert::Shape* gradYShape, const gert::Shape* xShape)
{
    int64_t gradYDimNum = gradYShape->GetDimNum();
    int64_t xDimNum = xShape->GetDimNum();

    if (gradYDimNum < 1 || xDimNum < 1) {
        D_OP_LOGE("SwigluGroupDualQuantBackward", "Input shape dimension must >= 1.");
        return GRAPH_FAILED;
    }

    if (gradYDimNum != xDimNum) {
        D_OP_LOGE("SwigluGroupDualQuantBackward", "gradY and x shape dimension must be same.");
        return GRAPH_FAILED;
    }

    for (int64_t i = 0; i < xDimNum; i++) {
        if (i < xDimNum - 1) {
            if (gradYShape->GetDim(i) != xShape->GetDim(i)) {
                D_OP_LOGE("SwigluGroupDualQuantBackward", "gradY and x shape must be same except last dim.");
                return GRAPH_FAILED;
            }
        } else {
            int64_t gradYDimLast = gradYShape->GetDim(i);
            int64_t xDimLast = xShape->GetDim(i);

            if (xDimLast % SPLIT_NUM != 0) {
                D_OP_LOGE("SwigluGroupDualQuantBackward", "Input x last dim must be divisible by 2.");
                return GRAPH_FAILED;
            }

            if (gradYDimLast != xDimLast / SPLIT_NUM) {
                D_OP_LOGE("SwigluGroupDualQuantBackward", "Input gradY last dim must be half of x last dim.");
                return GRAPH_FAILED;
            }
        }
    }

    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckWeightShape(const gert::Shape* weightShape, const gert::Shape* gradYShape,
                                        const gert::Shape* xShape)
{
    int64_t gradYDimNum = gradYShape->GetDimNum();
    int64_t gradYElementCount = 1;
    for (int64_t i = 0; i < gradYDimNum - 1; i++) {
        gradYElementCount *= gradYShape->GetDim(i);
    }

    int64_t xDimNum = xShape->GetDimNum();
    int64_t xElementCount = 1;
    for (int64_t i = 0; i < xDimNum - 1; i++) {
        xElementCount *= xShape->GetDim(i);
    }

    int64_t weightDimNum = weightShape->GetDimNum();
    int64_t weightElementCount = 1;
    for (int64_t i = 0; i < weightDimNum; i++) {
        weightElementCount *= weightShape->GetDim(i);
    }

    if (weightElementCount != gradYElementCount && weightElementCount != xElementCount) {
        D_OP_LOGE("SwigluGroupDualQuantBackward",
                  "weight element count must equal the product of gradY or x dimensions excluding the last dimension.");
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckYOriginShape(const gert::Shape* yOriginShape, const gert::Shape* gradYShape,
                                         int64_t gradYDimNum)
{
    int64_t yOriginDimNum = yOriginShape->GetDimNum();
    if (yOriginDimNum != gradYDimNum) {
        D_OP_LOGE("SwigluGroupDualQuantBackward", "yOrigin and gradY shape dimension must be same.");
        return GRAPH_FAILED;
    }

    for (int64_t i = 0; i < gradYDimNum; i++) {
        if (yOriginShape->GetDim(i) != gradYShape->GetDim(i)) {
            D_OP_LOGE("SwigluGroupDualQuantBackward", "yOrigin shape must be same as gradY.");
            return GRAPH_FAILED;
        }
    }

    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckGroupIndexShape(const gert::Shape* groupIndexShape)
{
    int64_t groupIndexDimNum = groupIndexShape->GetDimNum();
    if (groupIndexDimNum != 1) {
        D_OP_LOGE("SwigluGroupDualQuantBackward", "groupIndex must be 1D tensor.");
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferLegacyShape(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Enter SwigluGroupDualQuantBackward InferShape impl.");

    auto gradYShape = context->GetInputShape(INPUT_GRAD_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradYShape);

    auto xShape = context->GetInputShape(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    auto gradXShape = context->GetOutputShape(OUTPUT_GRAD_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradXShape);

    auto gradWeightShape = context->GetOutputShape(OUTPUT_GRAD_WEIGHT);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradWeightShape);

    if (CheckGradYAndXShape(gradYShape, xShape) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    *gradXShape = *xShape;

    int64_t gradYDimNum = gradYShape->GetDimNum();

    auto weightShape = context->GetOptionalInputShape(INPUT_WEIGHT);
    if (weightShape != nullptr) {
        if (CheckWeightShape(weightShape, gradYShape, xShape) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        *gradWeightShape = *weightShape;
    }

    auto yOriginShape = context->GetOptionalInputShape(INPUT_Y_ORIGIN);
    if (yOriginShape != nullptr) {
        if (CheckYOriginShape(yOriginShape, gradYShape, gradYDimNum) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }

    auto groupIndexShape = context->GetOptionalInputShape(INPUT_GROUP_INDEX);
    if (groupIndexShape != nullptr) {
        if (CheckGroupIndexShape(groupIndexShape) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }

    OP_LOGD(context, "SwigluGroupDualQuantBackward InferShape impl end.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferMxShape(gert::InferShapeContext* context)
{
    auto gradY = context->GetInputShape(INPUT_GRAD_Y);
    auto x = context->GetInputShape(INPUT_X);
    auto gradX = context->GetOutputShape(OUTPUT_GRAD_X);
    auto gradWeight = context->GetOutputShape(OUTPUT_GRAD_WEIGHT);
    auto y1 = context->GetOutputShape(OUTPUT_Y1);
    auto scale1 = context->GetOutputShape(OUTPUT_SCALE1);
    auto y2 = context->GetOutputShape(OUTPUT_Y2);
    auto scale2 = context->GetOutputShape(OUTPUT_SCALE2);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradY);
    OP_CHECK_NULL_WITH_CONTEXT(context, x);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale1);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale2);
    *gradX = *x;
    if (CheckGradYAndXShape(gradY, x) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    auto weight = context->GetOptionalInputShape(INPUT_WEIGHT);
    if (weight != nullptr && gradWeight != nullptr) {
        *gradWeight = *weight;
    } else if (gradWeight != nullptr) {
        SetEmpty(gradWeight);
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto dimAttr = attrs->GetAttrPointer<int64_t>(ATTR_DIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimAttr);
    int64_t rank = x->GetDimNum();
    if (rank < 1 || *dimAttr != -1) {
        return ge::GRAPH_FAILED;
    }
    int64_t dim = rank - 1;
    int64_t after = 1;
    for (int64_t i = dim + 1; i < rank; ++i) {
        if (x->GetDim(i) == UNKNOWN_SHAPE_DIM) {
            after = UNKNOWN_SHAPE_DIM;
            break;
        }
        after *= x->GetDim(i);
    }
    int64_t cut = x->GetDim(dim);
    int64_t width = cut == UNKNOWN_SHAPE_DIM || after == UNKNOWN_SHAPE_DIM ? UNKNOWN_SHAPE_DIM : cut * after;
    int64_t hidden = width == UNKNOWN_SHAPE_DIM ? UNKNOWN_SHAPE_DIM : width / 2;
    int64_t gradYSize = gradY->GetShapeSize();
    int64_t keep = gradYSize == UNKNOWN_SHAPE_DIM || hidden <= 0 ? UNKNOWN_SHAPE_DIM : gradYSize / hidden;

    y1->SetDimNum(2);
    y1->SetDim(0, keep);
    y1->SetDim(1, width);
    *y2 = *y1;
    scale1->SetDimNum(3);
    scale1->SetDim(0, keep);
    scale1->SetDim(1, width == UNKNOWN_SHAPE_DIM ? UNKNOWN_SHAPE_DIM : Ops::Base::CeilDiv(width, int64_t{64}));
    scale1->SetDim(2, 2);
    scale2->SetDimNum(3);
    auto groupIndex = context->GetOptionalInputShape(INPUT_GROUP_INDEX);
    if (groupIndex != nullptr && CheckGroupIndexShape(groupIndex) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    const int64_t scale2Rows = keep == UNKNOWN_SHAPE_DIM ? UNKNOWN_SHAPE_DIM :
        (groupIndex == nullptr ? Ops::Base::CeilDiv(keep, int64_t{64}) :
         keep / 64 + groupIndex->GetDim(0));
    scale2->SetDim(0, scale2Rows);
    scale2->SetDim(1, width);
    scale2->SetDim(2, 2);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForSwigluGroupDualQuantBackward(gert::InferShapeContext* context)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto quantMode = attrs->GetAttrPointer<int64_t>(ATTR_QUANT_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, quantMode);
    if (*quantMode == QUANT_DUAL_AXIS_MX) {
        return InferMxShape(context);
    }
    if (*quantMode != QUANT_NONE) {
        D_OP_LOGE("SwigluGroupDualQuantBackward", "quant_mode must be -1 or 5.");
        return ge::GRAPH_FAILED;
    }
    auto ret = InferLegacyShape(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    SetEmpty(context->GetOutputShape(OUTPUT_Y1));
    SetEmpty(context->GetOutputShape(OUTPUT_SCALE1));
    SetEmpty(context->GetOutputShape(OUTPUT_Y2));
    SetEmpty(context->GetOutputShape(OUTPUT_SCALE2));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSwigluGroupDualQuantBackward(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Enter SwigluGroupDualQuantBackward inferDataType impl.");

    auto gradYDtype = context->GetInputDataType(INPUT_GRAD_Y);
    auto xDtype = context->GetInputDataType(INPUT_X);

    if (gradYDtype != xDtype) {
        D_OP_LOGE("SwigluGroupDualQuantBackward", "input gradY and x dtype must be same.");
        return GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto quantMode = attrs->GetAttrPointer<int64_t>(ATTR_QUANT_MODE);
    auto dstType = attrs->GetAttrPointer<int64_t>(ATTR_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, quantMode);
    OP_CHECK_NULL_WITH_CONTEXT(context, dstType);

    if (*dstType != FP8_E5M2 && *dstType != FP8_E4M3FN) {
        D_OP_LOGE("SwigluGroupDualQuantBackward",
                  "dst_type must be 35 (FLOAT8_E5M2) or 36 (FLOAT8_E4M3FN).");
        return GRAPH_FAILED;
    }
    if (*quantMode == QUANT_DUAL_AXIS_MX && xDtype == ge::DT_FLOAT) {
        D_OP_LOGE("SwigluGroupDualQuantBackward",
                  "quant_mode=5 MX quantization supports only FLOAT16/BF16.");
        return GRAPH_FAILED;
    }

    const auto quantDtype = *dstType == FP8_E5M2 ? ge::DT_FLOAT8_E5M2 : ge::DT_FLOAT8_E4M3FN;
    context->SetOutputDataType(OUTPUT_GRAD_X, xDtype);
    context->SetOutputDataType(OUTPUT_Y1, quantDtype);
    context->SetOutputDataType(OUTPUT_SCALE1, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(OUTPUT_Y2, quantDtype);
    context->SetOutputDataType(OUTPUT_SCALE2, ge::DT_FLOAT8_E8M0);

    auto yOriginDesc = context->GetOptionalInputDesc(INPUT_Y_ORIGIN);
    if (yOriginDesc != nullptr) {
        auto yOriginDtype = yOriginDesc->GetDataType();
        if (yOriginDtype != xDtype) {
            D_OP_LOGE("SwigluGroupDualQuantBackward", "input y_origin and x dtype must be same.");
            return GRAPH_FAILED;
        }
    }

    auto weightDesc = context->GetOptionalInputDesc(INPUT_WEIGHT);
    if (weightDesc != nullptr) {
        context->SetOutputDataType(OUTPUT_GRAD_WEIGHT, ge::DT_FLOAT);
    }

    OP_LOGD(context, "SwigluGroupDualQuantBackward inferDataType impl end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluGroupDualQuantBackward)
    .InferShape(InferShapeForSwigluGroupDualQuantBackward)
    .InferDataType(InferDataTypeForSwigluGroupDualQuantBackward);

} // namespace ops

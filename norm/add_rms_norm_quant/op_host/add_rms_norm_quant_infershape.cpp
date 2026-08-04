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
#include <algorithm>

static constexpr int INPUT_X1_IDX = 0;
static constexpr int INPUT_X2_IDX = 1;
static constexpr int INPUT_GAMMA_IDX = 2;
static constexpr int INPUT_SCALES1_IDX = 3;
static constexpr int INPUT_SCALE2_IDX = 4;
static constexpr int INPUT_ZP1_IDX = 5;
static constexpr int INPUT_ZP2_IDX = 6;
static constexpr int INPUT_BETA_IDX = 7;
static constexpr int OUTPUT_Y1_IDX = 0;
static constexpr int OUTPUT_Y2_IDX = 1;
static constexpr int OUTPUT_X_IDX = 2;
static constexpr int OUTPUT_RESOUT_IDX = 3;
static constexpr int ATTR_INDEX_OF_DST_TYPE = 3;

using namespace ge;

namespace ops {
static const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {DT_INT8, DT_HIFLOAT8, DT_FLOAT8_E5M2,
                                                                  DT_FLOAT8_E4M3FN};

static ge::graphStatus CheckInputDtypeCombination(gert::InferDataTypeContext* context)
{
    auto x1Dtype = context->GetInputDataType(INPUT_X1_IDX);
    auto x2Dtype = context->GetInputDataType(INPUT_X2_IDX);
    auto gammaDtype = context->GetInputDataType(INPUT_GAMMA_IDX);
    auto scales1Dtype = context->GetInputDataType(INPUT_SCALES1_IDX);
    if (x1Dtype != x2Dtype || x1Dtype != gammaDtype) {
        OP_LOGE(context, "The dtypes of x1, x2 and gamma should be the same, but got x1=%d, x2=%d, gamma=%d.",
                static_cast<int>(x1Dtype), static_cast<int>(x2Dtype), static_cast<int>(gammaDtype));
        return ge::GRAPH_FAILED;
    }
    if (scales1Dtype != ge::DT_FLOAT && scales1Dtype != x1Dtype) {
        OP_LOGE(context, "The dtype of scales1 should be fp32 or same as x1, x1=%d, scales1=%d.",
                static_cast<int>(x1Dtype), static_cast<int>(scales1Dtype));
        return ge::GRAPH_FAILED;
    }
    auto scales2Dtype = context->GetOptionalInputDataType(INPUT_SCALE2_IDX);
    if (scales2Dtype != ge::DT_UNDEFINED && scales2Dtype != ge::DT_FLOAT && scales2Dtype != x1Dtype) {
        OP_LOGE(context, "The dtype of scales2 should be fp32 or same as x1, x1=%d, scales2=%d.",
                static_cast<int>(x1Dtype), static_cast<int>(scales2Dtype));
        return ge::GRAPH_FAILED;
    }
    auto betaDtype = context->GetOptionalInputDataType(INPUT_BETA_IDX);
    if (betaDtype != ge::DT_UNDEFINED && betaDtype != x1Dtype) {
        OP_LOGE(context, "The dtype of beta should be the same as x1, x1=%d, beta=%d.", static_cast<int>(x1Dtype),
                static_cast<int>(betaDtype));
        return ge::GRAPH_FAILED;
    }
    auto zp1Dtype = context->GetOptionalInputDataType(INPUT_ZP1_IDX);
    auto zp2Dtype = context->GetOptionalInputDataType(INPUT_ZP2_IDX);
    bool hasZp1 = (zp1Dtype != ge::DT_UNDEFINED);
    bool hasZp2 = (zp2Dtype != ge::DT_UNDEFINED);
    if (hasZp2 && scales2Dtype == ge::DT_UNDEFINED) {
        OP_LOGE(context, "The scales2 should not be null when zeroPoints2 exists.");
        return ge::GRAPH_FAILED;
    }
    ge::DataType zpDtype = ge::DT_UNDEFINED;
    if (hasZp1) {
        zpDtype = zp1Dtype;
    } else if (hasZp2) {
        zpDtype = zp2Dtype;
    }
    if (zpDtype != ge::DT_UNDEFINED) {
        if (x1Dtype == ge::DT_FLOAT) {
            if (zpDtype != ge::DT_FLOAT) {
                OP_LOGE(context, "The dtype of zero_points should be fp32 when x is fp32, but got %d.",
                        static_cast<int>(zpDtype));
                return ge::GRAPH_FAILED;
            }
        } else if (x1Dtype == ge::DT_FLOAT16) {
            if (scales1Dtype == ge::DT_FLOAT) {
                if (zpDtype != ge::DT_FLOAT && zpDtype != ge::DT_INT32) {
                    OP_LOGE(context,
                            "The dtype of zero_points should be fp32 or int32 when x is fp16 and scales1 is fp32, "
                            "but got %d.",
                            static_cast<int>(zpDtype));
                    return ge::GRAPH_FAILED;
                }
            } else if (scales1Dtype == ge::DT_FLOAT16) {
                if (zpDtype != ge::DT_FLOAT && zpDtype != ge::DT_FLOAT16 && zpDtype != ge::DT_INT8) {
                    OP_LOGE(context,
                            "The dtype of zero_points should be fp32, fp16 or int8 when x and scales1 are fp16, "
                            "but got %d.",
                            static_cast<int>(zpDtype));
                    return ge::GRAPH_FAILED;
                }
            }
        } else if (x1Dtype == ge::DT_BF16) {
            if (scales1Dtype == ge::DT_FLOAT) {
                if (zpDtype != ge::DT_FLOAT && zpDtype != ge::DT_INT32) {
                    OP_LOGE(context,
                            "The dtype of zero_points should be fp32 or int32 when x is bf16 and scales1 is fp32, "
                            "but got %d.",
                            static_cast<int>(zpDtype));
                    return ge::GRAPH_FAILED;
                }
            } else if (scales1Dtype == ge::DT_BF16) {
                if (zpDtype != ge::DT_FLOAT && zpDtype != ge::DT_BF16 && zpDtype != ge::DT_INT8) {
                    OP_LOGE(context,
                            "The dtype of zero_points should be fp32, bf16 or int8 when x and scales1 are bf16, "
                            "but got %d.",
                            static_cast<int>(zpDtype));
                    return ge::GRAPH_FAILED;
                }
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4AddRmsNormQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormQuant");

    // get input shapes
    const gert::Shape* x1Shape = context->GetInputShape(INPUT_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

    // get output shapes
    gert::Shape* y1Shape = context->GetOutputShape(OUTPUT_Y1_IDX);
    gert::Shape* y2Shape = context->GetOutputShape(OUTPUT_Y2_IDX);
    gert::Shape* xShape = context->GetOutputShape(OUTPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    *y1Shape = *x1Shape;
    *xShape = *x1Shape;

    const gert::Shape* scale2Shape = context->GetOptionalInputShape(INPUT_SCALE2_IDX);
    if (nullptr != scale2Shape && (scale2Shape->GetDimNum() != 0)) {
        *y2Shape = *x1Shape;
    } else {
        *y2Shape = gert::Shape({1});
    }

    OP_LOGD(context, "End to do InferShape4AddRmsNormQuant");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormQuant");
    if (CheckInputDtypeCombination(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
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
    OP_LOGD(context, "End to do InferDataType4AddRmsNormQuant");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormQuant).InferShape(InferShape4AddRmsNormQuant).InferDataType(InferDataType4AddRmsNormQuant);

static ge::graphStatus InferShape4AddRmsNormQuantV2(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormQuantV2");

    const gert::Shape* x1Shape = context->GetInputShape(INPUT_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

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

    const gert::Shape* scale2Shape = context->GetOptionalInputShape(INPUT_SCALE2_IDX);
    if (nullptr != scale2Shape && (scale2Shape->GetDimNum() != 0)) {
        *y2Shape = *x1Shape;
    } else {
        *y2Shape = gert::Shape({1});
    }

    OP_LOGD(context, "End to do InferShape4AddRmsNormQuantV2");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormQuantV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormQuantV2");
    if (CheckInputDtypeCombination(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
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

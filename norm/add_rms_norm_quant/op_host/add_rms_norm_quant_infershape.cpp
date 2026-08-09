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
#include <algorithm>
#include <string>
#include "log/log.h"
#include "register/op_impl_registry.h"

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

// 元组校验失败时一并给出合法集合，否则用户只知道"不行"、不知道该怎么改。内容与下面的
// IsValidQuantDtypeTuple 一一对应，改白名单时必须同步改这里。
static constexpr const char* SUPPORTED_TUPLE_HINT =
    "Supported (x, scales, zeroPoints) combinations are (fp16, fp32, int32), (bf16, fp32, int32), "
    "(fp32, fp32, fp32), (fp16, fp16, fp16), (bf16, bf16, bf16), (fp16, fp32, fp32), (bf16, fp32, fp32). "
    "When zeroPoints is absent, scales must be fp16 or fp32 for fp16 x, bf16 or fp32 for bf16 x, fp32 for fp32 x.";

// 可选输入缺省时 dtype 是 DT_UNDEFINED，打印成 "null" 比打印枚举名更贴近用户视角。
static std::string DtypeStr(ge::DataType dtype)
{
    return dtype == ge::DT_UNDEFINED ? "null" : Ops::Base::ToString(dtype);
}

// 合法的 (x, scales, zero_points) 元组，取自 op_host/config/ascend950/add_rms_norm_quant_binary.json
// 里实际编出来的 416 条 binary —— 不是照 OpDef 推的，规则以真实交付件为准。
static bool IsValidQuantDtypeTuple(ge::DataType xDtype, ge::DataType scalesDtype, ge::DataType zpDtype)
{
    if (zpDtype == ge::DT_UNDEFINED) {
        return (xDtype == ge::DT_FLOAT16 && (scalesDtype == ge::DT_FLOAT16 || scalesDtype == ge::DT_FLOAT)) ||
               (xDtype == ge::DT_BF16 && (scalesDtype == ge::DT_BF16 || scalesDtype == ge::DT_FLOAT)) ||
               (xDtype == ge::DT_FLOAT && scalesDtype == ge::DT_FLOAT);
    }
    return (xDtype == ge::DT_FLOAT16 && scalesDtype == ge::DT_FLOAT && zpDtype == ge::DT_INT32) ||
           (xDtype == ge::DT_BF16 && scalesDtype == ge::DT_FLOAT && zpDtype == ge::DT_INT32) ||
           (xDtype == ge::DT_FLOAT && scalesDtype == ge::DT_FLOAT && zpDtype == ge::DT_FLOAT) ||
           (xDtype == ge::DT_FLOAT16 && scalesDtype == ge::DT_FLOAT16 && zpDtype == ge::DT_FLOAT16) ||
           (xDtype == ge::DT_BF16 && scalesDtype == ge::DT_BF16 && zpDtype == ge::DT_BF16) ||
           (xDtype == ge::DT_FLOAT16 && scalesDtype == ge::DT_FLOAT && zpDtype == ge::DT_FLOAT) ||
           (xDtype == ge::DT_BF16 && scalesDtype == ge::DT_FLOAT && zpDtype == ge::DT_FLOAT);
}

static ge::graphStatus CheckInputDtypeCombination(gert::InferDataTypeContext* context)
{
    auto x1Dtype = context->GetRequiredInputDataType(INPUT_X1_IDX);
    auto x2Dtype = context->GetRequiredInputDataType(INPUT_X2_IDX);
    auto gammaDtype = context->GetRequiredInputDataType(INPUT_GAMMA_IDX);
    auto scales1Dtype = context->GetRequiredInputDataType(INPUT_SCALES1_IDX);
    if (x1Dtype != x2Dtype || x1Dtype != gammaDtype) {
        OP_LOGE(context, "The dtypes of x1, x2 and gamma should be the same, but got x1=%s, x2=%s, gamma=%s.",
                DtypeStr(x1Dtype).c_str(), DtypeStr(x2Dtype).c_str(), DtypeStr(gammaDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    auto scales2Dtype = context->GetOptionalInputDataType(INPUT_SCALE2_IDX);
    if (scales2Dtype != ge::DT_UNDEFINED && scales2Dtype != scales1Dtype) {
        OP_LOGE(context, "The dtypes of scales1 and scales2 should be the same, but got scales1=%s, scales2=%s.",
                DtypeStr(scales1Dtype).c_str(), DtypeStr(scales2Dtype).c_str());
        return ge::GRAPH_FAILED;
    }
    auto betaDtype = context->GetOptionalInputDataType(INPUT_BETA_IDX);
    if (betaDtype != ge::DT_UNDEFINED && betaDtype != x1Dtype) {
        OP_LOGE(context, "The dtype of beta should be the same as x1, x1=%s, beta=%s.", DtypeStr(x1Dtype).c_str(),
                DtypeStr(betaDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    auto zp1Dtype = context->GetOptionalInputDataType(INPUT_ZP1_IDX);
    auto zp2Dtype = context->GetOptionalInputDataType(INPUT_ZP2_IDX);
    bool hasZp1 = (zp1Dtype != ge::DT_UNDEFINED);
    bool hasZp2 = (zp2Dtype != ge::DT_UNDEFINED);
    // scales2 缺失、zero_points2 存在是合法组合：此时 y2 按 scale=1 量化，只加 zero_points2。
    // 依据 op_host/config/ascend950/add_rms_norm_quant_binary.json —— 该组合有 112 条已编译
    // binary，zero_points2 的 dtype 由 (x, scales1, zp2) 元组约束。910/310 上 tiling 直接忽略
    // zp2，其 OpDef 单列同时决定 scales1/scales2/zp1/zp2，元组必然成立，故此处不会误拦。
    // zp2 一律用 scales1 配对：上面已保证 scales2 要么缺省、要么与 scales1 同型。
    if (!IsValidQuantDtypeTuple(x1Dtype, scales1Dtype, zp1Dtype) ||
        (hasZp2 && !IsValidQuantDtypeTuple(x1Dtype, scales1Dtype, zp2Dtype))) {
        OP_LOGE(context,
                "Unsupported quantization dtype tuple: x=%s, scales1=%s, zeroPoints1=%s, scales2=%s, "
                "zeroPoints2=%s. %s",
                DtypeStr(x1Dtype).c_str(), DtypeStr(scales1Dtype).c_str(), DtypeStr(zp1Dtype).c_str(),
                DtypeStr(scales2Dtype).c_str(), DtypeStr(zp2Dtype).c_str(), SUPPORTED_TUPLE_HINT);
        return ge::GRAPH_FAILED;
    }
    if (hasZp1 && hasZp2 && zp1Dtype != zp2Dtype) {
        OP_LOGE(context, "The dtypes of zeroPoints1 and zeroPoints2 should be the same, but got %s and %s.",
                DtypeStr(zp1Dtype).c_str(), DtypeStr(zp2Dtype).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDstDataType(gert::InferDataTypeContext* context, ge::DataType& yDtype)
{
    yDtype = ge::DT_INT8;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* dstDtype = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (dstDtype != nullptr) {
            yDtype = static_cast<ge::DataType>(*dstDtype);
            OP_CHECK_IF(std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                        OP_LOGE(context,
                                "attr dst_type only support int8, hifloat8, float8_e5m2, float8_e4m3fn, but got %s.",
                                DtypeStr(yDtype).c_str()),
                        return ge::GRAPH_FAILED);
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

static ge::graphStatus InferDataType4AddRmsNormQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormQuant");
    if (CheckInputDtypeCombination(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType yDtype = ge::DT_INT8;
    if (InferDstDataType(context, yDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_Y1_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_Y2_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_X_IDX, context->GetRequiredInputDataType(INPUT_X1_IDX));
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

static ge::graphStatus InferDataType4AddRmsNormQuantV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormQuantV2");
    if (CheckInputDtypeCombination(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType yDtype = ge::DT_INT8;
    if (InferDstDataType(context, yDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_Y1_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_Y2_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_X_IDX, context->GetRequiredInputDataType(INPUT_X1_IDX));
    context->SetOutputDataType(OUTPUT_RESOUT_IDX, context->GetRequiredInputDataType(INPUT_X1_IDX));
    OP_LOGD(context, "End to do InferDataType4AddRmsNormQuantV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormQuantV2)
    .InferShape(InferShape4AddRmsNormQuantV2)
    .InferDataType(InferDataType4AddRmsNormQuantV2);
} // namespace ops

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
 * \file rms_norm_quant_v3_infershape.cpp
 * \brief
 */
#include <algorithm>
#include <string>
#include <utility>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

static constexpr int INPUT_X_IDX = 0;
static constexpr int INPUT_GAMMA_IDX = 1;
static constexpr int INPUT_SCALES1_IDX = 2;
static constexpr int INPUT_SCALES2_IDX = 3;
static constexpr int INPUT_ZP1_IDX = 4;
static constexpr int INPUT_ZP2_IDX = 5;
static constexpr int INPUT_BETA_IDX = 6;
static constexpr int OUTPUT_Y1_IDX = 0;
static constexpr int OUTPUT_Y2_IDX = 1;
static constexpr int OUTPUT_RSTD_IDX = 2;
static constexpr int ATTR_INDEX_OF_DST_TYPE = 2;
static constexpr int ATTR_INDEX_OF_OUTPUT_RSTD = 3;

using namespace ge;
using namespace Ops::Base;

namespace ops {
static const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FLOAT8_E5M2,
                                                                  DT_FLOAT8_E4M3FN};

// 元组校验失败时一并给出合法集合，否则用户只知道"不行"、不知道该怎么改。内容与下面的
// IsValidQuantDtypeTuple 一一对应，改白名单时必须同步改这里。
static constexpr const char* SUPPORTED_TUPLE_HINT =
    "Supported (x, scales, zeroPoints) combinations are (fp16, fp32, int32), (bf16, fp32, int32), "
    "(fp32, fp32, fp32), (fp16, fp16, fp16), (bf16, bf16, bf16), (fp16, fp32, fp32), (bf16, fp32, fp32), "
    "(fp16, fp16, int8), (bf16, bf16, int8). "
    "When zeroPoints is absent, scales must be fp16 or fp32 for fp16 x, bf16 or fp32 for bf16 x, fp32 for fp32 x.";

// 可选输入缺省时 dtype 是 DT_UNDEFINED，打印成 "null" 比打印枚举名更贴近用户视角。
static std::string DtypeStr(ge::DataType dtype)
{
    return dtype == ge::DT_UNDEFINED ? "null" : Ops::Base::ToString(dtype);
}

// 合法的 (x, scales, zero_points) 元组，取自 op_host/config/ascend950/rms_norm_quant_v3_binary.json
// 里实际编出来的 460 条 binary —— 不是照 OpDef 推的，规则以真实交付件为准。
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
           (xDtype == ge::DT_BF16 && scalesDtype == ge::DT_FLOAT && zpDtype == ge::DT_FLOAT) ||
           (xDtype == ge::DT_FLOAT16 && scalesDtype == ge::DT_FLOAT16 && zpDtype == ge::DT_INT8) ||
           (xDtype == ge::DT_BF16 && scalesDtype == ge::DT_BF16 && zpDtype == ge::DT_INT8);
}

static ge::graphStatus CheckInputDtypeCombination(gert::InferDataTypeContext* context)
{
    auto xDtype = context->GetRequiredInputDataType(INPUT_X_IDX);
    auto gammaDtype = context->GetRequiredInputDataType(INPUT_GAMMA_IDX);
    auto scales1Dtype = context->GetRequiredInputDataType(INPUT_SCALES1_IDX);
    if (xDtype != gammaDtype) {
        OP_LOGE(context, "The dtypes of x and gamma should be the same, but got x=%s, gamma=%s.",
                DtypeStr(xDtype).c_str(), DtypeStr(gammaDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    auto scales2Dtype = context->GetOptionalInputDataType(INPUT_SCALES2_IDX);
    if (scales2Dtype != ge::DT_UNDEFINED && scales2Dtype != scales1Dtype) {
        OP_LOGE(context, "The dtypes of scales1 and scales2 should be the same, but got scales1=%s, scales2=%s.",
                DtypeStr(scales1Dtype).c_str(), DtypeStr(scales2Dtype).c_str());
        return ge::GRAPH_FAILED;
    }
    auto betaDtype = context->GetOptionalInputDataType(INPUT_BETA_IDX);
    if (betaDtype != ge::DT_UNDEFINED && betaDtype != xDtype) {
        OP_LOGE(context, "The dtype of beta should be the same as x, x=%s, beta=%s.", DtypeStr(xDtype).c_str(),
                DtypeStr(betaDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    auto zp1Dtype = context->GetOptionalInputDataType(INPUT_ZP1_IDX);
    auto zp2Dtype = context->GetOptionalInputDataType(INPUT_ZP2_IDX);
    bool hasZp1 = (zp1Dtype != ge::DT_UNDEFINED);
    bool hasZp2 = (zp2Dtype != ge::DT_UNDEFINED);
    // 与 add 系列不同：V3 的 binary.json 里 "scales2 缺失 + zero_points2 存在" 是 0 条，拒绝是对的。
    if (hasZp2 && scales2Dtype == ge::DT_UNDEFINED) {
        OP_LOGE(context, "The scales2 should not be null when zeroPoints2 exists.");
        return ge::GRAPH_FAILED;
    }
    if (!IsValidQuantDtypeTuple(xDtype, scales1Dtype, zp1Dtype) ||
        (hasZp2 && !IsValidQuantDtypeTuple(xDtype, scales2Dtype, zp2Dtype))) {
        OP_LOGE(context,
                "Unsupported quantization dtype tuple: x=%s, scales1=%s, zeroPoints1=%s, scales2=%s, "
                "zeroPoints2=%s. %s",
                DtypeStr(xDtype).c_str(), DtypeStr(scales1Dtype).c_str(), DtypeStr(zp1Dtype).c_str(),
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

static ge::graphStatus CheckInt4LastDim(gert::InferShapeContext* context)
{
    auto* attrs = context->GetAttrs();
    const int32_t* dstType = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
    if (dstType == nullptr || static_cast<ge::DataType>(*dstType) != ge::DT_INT4) {
        return ge::GRAPH_SUCCESS;
    }
    const std::pair<int, const char*> inputInfo[] = {
        {INPUT_X_IDX, "x"}, {INPUT_GAMMA_IDX, "gamma"}, {INPUT_BETA_IDX, "beta"}};
    for (const auto& item : inputInfo) {
        const gert::Shape* shape = item.first == INPUT_BETA_IDX ? context->GetOptionalInputShape(item.first) :
                                                                  context->GetInputShape(item.first);
        if (shape == nullptr || IsUnknownRank(*shape)) {
            continue;
        }
        // scalar 在 tiling 中会被 EnsureNotScalar 归一成 {1}，逻辑末维为 1，同样不满足 INT4 两元素一字节的打包要求
        int64_t lastDim = shape->GetDimNum() == 0 ? 1 : shape->GetDim(shape->GetDimNum() - 1);
        if (lastDim >= 0 && lastDim % 2 != 0) {
            OP_LOGE(context, "The last dimension of %s must be even when dst_type is int4, but got %ld.", item.second,
                    lastDim);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4RmsNormQuantV3(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4RmsNormQuantV3");

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    if (CheckInt4LastDim(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* gammaShape = context->GetInputShape(INPUT_GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    gert::Shape* y1Shape = context->GetOutputShape(OUTPUT_Y1_IDX);
    gert::Shape* y2Shape = context->GetOutputShape(OUTPUT_Y2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);

    *y1Shape = *xShape;
    *y2Shape = *xShape;

    // rstd shape: A dims preserved, R dims set to 1
    auto* attrs = context->GetAttrs();
    const bool* outputRstdPtr = (attrs != nullptr) ? attrs->GetAttrPointer<bool>(ATTR_INDEX_OF_OUTPUT_RSTD) : nullptr;
    bool rstdEnable = (outputRstdPtr != nullptr) ? *outputRstdPtr : false;

    gert::Shape* rstdShape = context->GetOutputShape(OUTPUT_RSTD_IDX);
    if (rstdEnable) {
        OP_CHECK_NULL_WITH_CONTEXT(context, rstdShape);
    }

    if (IsUnknownRank(*xShape) || IsUnknownRank(*gammaShape)) {
        SetUnknownRank(*y1Shape);
        SetUnknownRank(*y2Shape);
        if (rstdEnable) {
            SetUnknownRank(*rstdShape);
        }
        OP_LOGI(context, "End InferShape with unknown rank.");
        return GRAPH_SUCCESS;
    }

    size_t xDimNum = xShape->GetDimNum();
    size_t gammaDimNum = gammaShape->GetDimNum();
    if (rstdEnable) {
        rstdShape->SetDimNum(xDimNum);
        for (size_t i = 0; i < xDimNum; i++) {
            if (i < xDimNum - gammaDimNum) {
                rstdShape->SetDim(i, xShape->GetDim(i));
            } else {
                rstdShape->SetDim(i, 1);
            }
        }
    }

    OP_LOGD(context, "End to do InferShape4RmsNormQuantV3");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4RmsNormQuantV3(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4RmsNormQuantV3");
    if (CheckInputDtypeCombination(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType yDtype = ge::DT_INT8;
    bool rstdEnable = false;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* dstDtype = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (dstDtype != nullptr) {
            yDtype = static_cast<ge::DataType>(*dstDtype);
            OP_CHECK_IF(
                std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                OP_LOGE(context,
                        "attr dst_type only support int8, int4, hifloat8, float8_e5m2, float8_e4m3fn, but got %s.",
                        DtypeStr(yDtype).c_str()),
                return ge::GRAPH_FAILED);
        }
        const bool* outputRstd = attrs->GetAttrPointer<bool>(ATTR_INDEX_OF_OUTPUT_RSTD);
        if (outputRstd != nullptr) {
            rstdEnable = *outputRstd;
        }
    }
    context->SetOutputDataType(OUTPUT_Y1_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_Y2_IDX, yDtype);
    if (rstdEnable) {
        context->SetOutputDataType(OUTPUT_RSTD_IDX, ge::DT_FLOAT);
    }
    OP_LOGD(context, "End to do InferDataType4RmsNormQuantV3");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormQuantV3).InferShape(InferShape4RmsNormQuantV3).InferDataType(InferDataType4RmsNormQuantV3);
} // namespace ops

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
 * \file rms_norm_quant_v3_graph_infer.cpp
 * \brief RmsNormQuantV3 graph infer resource.
 */

#include <algorithm>
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr int INPUT_X_IDX = 0;
constexpr int INPUT_GAMMA_IDX = 1;
constexpr int INPUT_SCALES1_IDX = 2;
constexpr int INPUT_SCALES2_IDX = 3;
constexpr int INPUT_ZP1_IDX = 4;
constexpr int INPUT_ZP2_IDX = 5;
constexpr int INPUT_BETA_IDX = 6;
constexpr int OUTPUT_Y1_IDX = 0;
constexpr int OUTPUT_Y2_IDX = 1;
constexpr int OUTPUT_RSTD_IDX = 2;
constexpr int ATTR_INDEX_OF_DST_TYPE = 2;
constexpr int ATTR_INDEX_OF_OUTPUT_RSTD = 3;

const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {ge::DT_INT8, ge::DT_INT4, ge::DT_HIFLOAT8,
                                                           ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN};

bool IsValidQuantDtypeTuple(ge::DataType xDtype, ge::DataType scalesDtype, ge::DataType zpDtype)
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

ge::graphStatus CheckInputDtypeCombination(gert::InferDataTypeContext* context)
{
    auto xDtype = context->GetRequiredInputDataType(INPUT_X_IDX);
    auto gammaDtype = context->GetRequiredInputDataType(INPUT_GAMMA_IDX);
    auto scales1Dtype = context->GetRequiredInputDataType(INPUT_SCALES1_IDX);
    if (xDtype != gammaDtype) {
        OP_LOGE(context, "The dtypes of x and gamma should be the same, but got x=%d, gamma=%d.",
                static_cast<int>(xDtype), static_cast<int>(gammaDtype));
        return ge::GRAPH_FAILED;
    }
    auto scales2Dtype = context->GetOptionalInputDataType(INPUT_SCALES2_IDX);
    if (scales2Dtype != ge::DT_UNDEFINED && scales2Dtype != scales1Dtype) {
        OP_LOGE(context, "The dtypes of scales1 and scales2 should be the same, but got scales1=%d, scales2=%d.",
                static_cast<int>(scales1Dtype), static_cast<int>(scales2Dtype));
        return ge::GRAPH_FAILED;
    }
    auto betaDtype = context->GetOptionalInputDataType(INPUT_BETA_IDX);
    if (betaDtype != ge::DT_UNDEFINED && betaDtype != xDtype) {
        OP_LOGE(context, "The dtype of beta should be the same as x, x=%d, beta=%d.", static_cast<int>(xDtype),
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
    if (!IsValidQuantDtypeTuple(xDtype, scales1Dtype, zp1Dtype) ||
        (hasZp2 && !IsValidQuantDtypeTuple(xDtype, scales2Dtype, zp2Dtype))) {
        OP_LOGE(context,
                "Unsupported quantization dtype tuple: x=%d, scales1=%d, zeroPoints1=%d, scales2=%d, "
                "zeroPoints2=%d.",
                static_cast<int>(xDtype), static_cast<int>(scales1Dtype), static_cast<int>(zp1Dtype),
                static_cast<int>(scales2Dtype), static_cast<int>(zp2Dtype));
        return ge::GRAPH_FAILED;
    }
    if (hasZp1 && hasZp2 && zp1Dtype != zp2Dtype) {
        OP_LOGE(context, "The dtypes of zeroPoints1 and zeroPoints2 should be the same, but got %d and %d.",
                static_cast<int>(zp1Dtype), static_cast<int>(zp2Dtype));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4RmsNormQuantV3(gert::InferDataTypeContext* context)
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
            OP_CHECK_IF(std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                        OP_LOGE(context, "attr dst_type only support int8, int4, hifloat8, float8_e5m2, float8_e4m3fn"),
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
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP(RmsNormQuantV3).InferDataType(InferDataType4RmsNormQuantV3);
} // namespace ops

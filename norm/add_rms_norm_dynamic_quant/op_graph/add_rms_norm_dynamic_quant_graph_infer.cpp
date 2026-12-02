/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include "add_rms_norm_dynamic_quant_infer_dtype_common.h"

namespace ops {
using namespace ge;

static constexpr int X1_IDX = 0;
static constexpr int Y1_IDX = 0;
static constexpr int Y2_IDX = 1;
static constexpr int X_IDX = 2;
static constexpr int OUT_SCALE1_IDX = 3;
static constexpr int OUT_SCALE2_IDX = 4;
static constexpr int ATTR_INDEX_OF_DST_TYPE = 2;
static const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {DT_INT8, DT_HIFLOAT8, DT_FLOAT8_E5M2,
                                                                  DT_FLOAT8_E4M3FN, DT_INT4};

static graphStatus InferDataType4AddRmsNormDynamicQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormDynamicQuant");
    if (AddRmsNormDynamicQuantCheck::CheckInputDtypes(context) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    ge::DataType yDtype = ge::DT_INT8;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* pDstDtype = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (pDstDtype != nullptr) {
            int32_t dstDtype = *pDstDtype;
            yDtype = static_cast<ge::DataType>(dstDtype);
            OP_CHECK_IF(
                std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "dst_type", std::to_string(static_cast<int>(yDtype)).c_str(),
                    "attr dst_type only support 2(int8), 29(int4), 34(hifloat8), 35(float8_e5m2), 36(float8_e4m3fn)"),
                return ge::GRAPH_FAILED);
        }
    }
    context->SetOutputDataType(Y1_IDX, yDtype);
    context->SetOutputDataType(Y2_IDX, yDtype);
    context->SetOutputDataType(X_IDX, context->GetInputDataType(X1_IDX));
    context->SetOutputDataType(OUT_SCALE1_IDX, DT_FLOAT);
    context->SetOutputDataType(OUT_SCALE2_IDX, DT_FLOAT);
    OP_LOGD(context, "End to do InferDataType4AddRmsNormDynamicQuant");
    return GRAPH_SUCCESS;
}

IMPL_OP(AddRmsNormDynamicQuant).InferDataType(InferDataType4AddRmsNormDynamicQuant);
} // namespace ops

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../add_rms_norm_dynamic_quant/op_graph/add_rms_norm_dynamic_quant_infer_dtype_common.h"

namespace ops {
using namespace ge;

static constexpr int X1_IDX = 0;
static constexpr int Y1_IDX = 0;
static constexpr int Y2_IDX = 1;
static constexpr int Y3_IDX = 2;
static constexpr int Y4_IDX = 3;
static constexpr int X_IDX = 4;
static constexpr int OUT_SCALE1_IDX = 5;
static constexpr int OUT_SCALE2_IDX = 6;
static constexpr int ATTR_DST_TYPE_IDX = 2;

static graphStatus InferDataType4AddRmsNormDynamicQuantV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4AddRmsNormDynamicQuantV2");
    if (AddRmsNormDynamicQuantCheck::CheckInputDtypes(context) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int32_t* dstDtype = attrs->GetAttrPointer<int32_t>(ATTR_DST_TYPE_IDX);
    ge::DataType outDtype = ge::DT_INT8;
    if (dstDtype != nullptr) {
        outDtype = static_cast<ge::DataType>(*dstDtype);
    }
    OP_CHECK_IF(outDtype != DT_INT8 && outDtype != DT_INT4 && outDtype != DT_HIFLOAT8 && outDtype != DT_FLOAT8_E5M2 &&
                    outDtype != DT_FLOAT8_E4M3FN,
                OP_LOGE(context, "dst_type must be INT8, INT4, HIFLOAT8, FLOAT8_E5M2 or FLOAT8_E4M3FN."),
                return GRAPH_FAILED);
    context->SetOutputDataType(Y1_IDX, outDtype);
    context->SetOutputDataType(Y2_IDX, outDtype);
    context->SetOutputDataType(Y3_IDX, DT_FLOAT);
    context->SetOutputDataType(Y4_IDX, context->GetInputDataType(X1_IDX));
    context->SetOutputDataType(X_IDX, context->GetInputDataType(X1_IDX));
    context->SetOutputDataType(OUT_SCALE1_IDX, DT_FLOAT);
    context->SetOutputDataType(OUT_SCALE2_IDX, DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4AddRmsNormDynamicQuantV2");
    return GRAPH_SUCCESS;
}

IMPL_OP(AddRmsNormDynamicQuantV2).InferDataType(InferDataType4AddRmsNormDynamicQuantV2);
} // namespace ops

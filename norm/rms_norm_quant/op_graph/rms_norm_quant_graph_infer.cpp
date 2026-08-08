/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_quant_graph_infer.cpp
 * \brief RmsNormQuant graph infer resource.
 */

#include <cstddef>
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
// IR 原型定义中的输入序号。beta 在 310P/310B/Kirin 配置中是 OPTIONAL，未实例化时后续输入的
// 物理位置会前移，因此这里必须使用按 IR 序号取值的接口，不能用按实例位置取值的 GetInputDataType。
constexpr size_t IR_INPUT_X = 0;
constexpr size_t IR_INPUT_GAMMA = 1;
constexpr size_t IR_INPUT_BETA = 2;
constexpr size_t IR_INPUT_SCALE = 3;
constexpr size_t IR_INPUT_OFFSET = 4;
constexpr size_t OUTPUT_Y = 0;
constexpr size_t ATTR_DST_TYPE = 3;

ge::graphStatus CheckInputDtypeCombination(gert::InferDataTypeContext* context)
{
    auto xDtype = context->GetRequiredInputDataType(IR_INPUT_X);
    auto gammaDtype = context->GetRequiredInputDataType(IR_INPUT_GAMMA);
    if (xDtype != gammaDtype) {
        OP_LOGE(context, "The dtypes of x and gamma should be the same, but got x=%d, gamma=%d.",
                static_cast<int>(xDtype), static_cast<int>(gammaDtype));
        return ge::GRAPH_FAILED;
    }
    auto betaDtype = context->GetOptionalInputDataType(IR_INPUT_BETA);
    if (betaDtype != ge::DT_UNDEFINED && betaDtype != xDtype) {
        OP_LOGE(context, "The dtype of beta should be the same as x, x=%d, beta=%d.", static_cast<int>(xDtype),
                static_cast<int>(betaDtype));
        return ge::GRAPH_FAILED;
    }
    auto scaleDtype = context->GetRequiredInputDataType(IR_INPUT_SCALE);
    if ((xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_BF16) || scaleDtype != xDtype) {
        OP_LOGE(context,
                "The dtypes of x, gamma and scale must be all fp16 or all bf16, but got x=%d, "
                "scale=%d.",
                static_cast<int>(xDtype), static_cast<int>(scaleDtype));
        return ge::GRAPH_FAILED;
    }
    auto offsetDtype = context->GetRequiredInputDataType(IR_INPUT_OFFSET);
    if (offsetDtype != ge::DT_INT8) {
        OP_LOGE(context, "The dtype of offset must be int8, but got %d.", static_cast<int>(offsetDtype));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4RmsNormQuant(gert::InferDataTypeContext* context)
{
    if (CheckInputDtypeCombination(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType yDtype = ge::DT_INT8;
    auto* attrs = context->GetAttrs();
    auto* dstType = attrs == nullptr ? nullptr : attrs->GetInt(ATTR_DST_TYPE);
    if (dstType != nullptr) {
        yDtype = static_cast<ge::DataType>(*dstType);
    }
    if (yDtype != ge::DT_INT8 && yDtype != ge::DT_INT4) {
        OP_LOGE(context, "The dtype of y must be int8 or int4, but got %d.", static_cast<int>(yDtype));
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_Y, yDtype);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP(RmsNormQuant).InferDataType(InferDataType4RmsNormQuant);
} // namespace ops

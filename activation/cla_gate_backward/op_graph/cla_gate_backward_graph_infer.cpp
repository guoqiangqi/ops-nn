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
 * \file cla_gate_backward_graph_infer.cpp
 * \brief cla_gate_backward operator graph infer resource
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t CLA_GATE_BACKWARD_IN_GRAD_MERGED_IDX = 0;
static constexpr size_t CLA_GATE_BACKWARD_IN_GLOBAL_ATTN_IDX = 1;
static constexpr size_t CLA_GATE_BACKWARD_IN_LOCAL_ATTN_IDX = 2;
static constexpr size_t CLA_GATE_BACKWARD_IN_GLOBAL_LOGITS_IDX = 3;
static constexpr size_t CLA_GATE_BACKWARD_IN_LOCAL_LOGITS_IDX = 4;
static constexpr size_t CLA_GATE_BACKWARD_OUT_GRAD_GLOBAL_ATTN_OUT_IDX = 0;
static constexpr size_t CLA_GATE_BACKWARD_OUT_GRAD_LOCAL_ATTN_OUT_IDX = 1;
static constexpr size_t CLA_GATE_BACKWARD_OUT_GRAD_GLOBAL_GATE_LOGITS_OUT_IDX = 2;
static constexpr size_t CLA_GATE_BACKWARD_OUT_GRAD_LOCAL_GATE_LOGITS_OUT_IDX = 3;

// 高进高出：分支梯度 dtype 与 grad_merged 一致，logits 梯度 dtype 与 gate logits 一致。
// 本算子不做梯度量化，dtype 推导不涉及任何转换。
static ge::graphStatus InferDataType4ClaGateBackward(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4ClaGateBackward");

    const ge::DataType gradDtype = context->GetInputDataType(CLA_GATE_BACKWARD_IN_GRAD_MERGED_IDX);
    const ge::DataType globalAttnDtype = context->GetInputDataType(CLA_GATE_BACKWARD_IN_GLOBAL_ATTN_IDX);
    const ge::DataType localAttnDtype = context->GetInputDataType(CLA_GATE_BACKWARD_IN_LOCAL_ATTN_IDX);
    const ge::DataType globalLogitsDtype = context->GetInputDataType(CLA_GATE_BACKWARD_IN_GLOBAL_LOGITS_IDX);
    const ge::DataType localLogitsDtype = context->GetInputDataType(CLA_GATE_BACKWARD_IN_LOCAL_LOGITS_IDX);

    OP_CHECK_IF(globalAttnDtype != gradDtype || localAttnDtype != gradDtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    "ClaGateBackward", "grad_merged, global_attn, local_attn",
                    (Ops::Base::ToString(gradDtype) + ", " + Ops::Base::ToString(globalAttnDtype) + ", " +
                     Ops::Base::ToString(localAttnDtype))
                        .c_str(),
                    "grad_merged, global_attn and local_attn must have the same dtype"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(globalLogitsDtype != gradDtype || localLogitsDtype != gradDtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    "ClaGateBackward", "gate_logits",
                    (Ops::Base::ToString(globalLogitsDtype) + ", " + Ops::Base::ToString(localLogitsDtype)).c_str(),
                    "gate logits dtype must be the same as grad_merged"),
                return ge::GRAPH_FAILED);

    auto ret = context->SetOutputDataType(CLA_GATE_BACKWARD_OUT_GRAD_GLOBAL_ATTN_OUT_IDX, gradDtype);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = context->SetOutputDataType(CLA_GATE_BACKWARD_OUT_GRAD_LOCAL_ATTN_OUT_IDX, gradDtype);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = context->SetOutputDataType(CLA_GATE_BACKWARD_OUT_GRAD_GLOBAL_GATE_LOGITS_OUT_IDX, gradDtype);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = context->SetOutputDataType(CLA_GATE_BACKWARD_OUT_GRAD_LOCAL_GATE_LOGITS_OUT_IDX, gradDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataType4ClaGateBackward");
    return ret;
}

IMPL_OP(ClaGateBackward).InferDataType(InferDataType4ClaGateBackward);

}; // namespace ops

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
 * \file mlp_muon_acc_infershape.cpp
 * \brief MlpMuonAcc shape/dtype 推导：param_out 形状与 param 一致，dtype 与 param 一致
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t MLP_MUON_ACC_INPUT_PARAM_INDEX = 0;
static constexpr size_t MLP_MUON_ACC_OUTPUT_PARAM_OUT_INDEX = 0;

static graphStatus InferShape4MlpMuonAcc(gert::InferShapeContext* context)
{
    const gert::Shape* paramShape = context->GetInputShape(MLP_MUON_ACC_INPUT_PARAM_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, paramShape);
    gert::Shape* paramOutShape = context->GetOutputShape(MLP_MUON_ACC_OUTPUT_PARAM_OUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, paramOutShape);

    *paramOutShape = *paramShape;
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4MlpMuonAcc(gert::InferDataTypeContext* context)
{
    auto paramDtype = context->GetInputDataType(MLP_MUON_ACC_INPUT_PARAM_INDEX);
    context->SetOutputDataType(MLP_MUON_ACC_OUTPUT_PARAM_OUT_INDEX, paramDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpMuonAcc).InferShape(InferShape4MlpMuonAcc).InferDataType(InferDataType4MlpMuonAcc);
} // namespace ops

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
 * \file in_training_update_grad_gamma_beta_graph_infer.cpp
 * \brief Graph-only data type inference for INTrainingUpdateGradGammaBeta.
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t INPUT_RES_GAMMA_INDEX = 0;
constexpr size_t INPUT_RES_BETA_INDEX = 1;
constexpr size_t OUTPUT_PD_GAMMA_INDEX = 0;
constexpr size_t OUTPUT_PD_BETA_INDEX = 1;

ge::graphStatus InferDataType4INTrainingUpdateGradGammaBeta(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType gammaDtype = context->GetInputDataType(INPUT_RES_GAMMA_INDEX);
    const ge::DataType betaDtype = context->GetInputDataType(INPUT_RES_BETA_INDEX);
    if (gammaDtype != ge::DT_FLOAT || betaDtype != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "res_gamma and res_beta must both be float32");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(OUTPUT_PD_GAMMA_INDEX, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "failed to set pd_gamma dtype to float32");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(OUTPUT_PD_BETA_INDEX, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "failed to set pd_beta dtype to float32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP(INTrainingUpdateGradGammaBeta).InferDataType(InferDataType4INTrainingUpdateGradGammaBeta);
} // namespace ops

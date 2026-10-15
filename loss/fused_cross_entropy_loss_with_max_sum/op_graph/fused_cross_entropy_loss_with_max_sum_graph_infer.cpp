/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_cross_entropy_loss_with_max_sum_graph_infer.cpp
 * \brief InferDataType for FusedCrossEntropyLossWithMaxSum (outputs always float32)
 */
#include "exe_graph/runtime/infer_datatype_context.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t OUTPUT_LOSS_IDX = 0;
constexpr size_t OUTPUT_SOFTMAX_IDX = 1;
} // namespace

ge::graphStatus InferDataTypeForFusedCrossEntropyLossWithMaxSum(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "Infer loss/softmax dtype as DT_FLOAT.");
    if (context->SetOutputDataType(OUTPUT_LOSS_IDX, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set loss output dtype.");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(OUTPUT_SOFTMAX_IDX, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set softmax output dtype.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(FusedCrossEntropyLossWithMaxSum).InferDataType(InferDataTypeForFusedCrossEntropyLossWithMaxSum);
} // namespace ops

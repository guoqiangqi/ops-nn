/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/compute_node_info.h"
#include "../op_host/gru_block_cell_grad_infer_common.h"
namespace ops {
using namespace gru_block_cell_grad;
static ge::graphStatus InferDataTypeForGRUBlockCellGrad(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const char* node = (context->GetNodeName() != nullptr) ? context->GetNodeName() : "GRUBlockCellGrad";

    // 1) compile-time desc checks: dtype fp32 / format ND (inputs + outputs)
    if (!TensorDescsAreLegal(context, node)) {
        return ge::GRAPH_FAILED;
    }

    // 2) input dtypes must be float32 (10 required inputs)
    for (size_t i = 0; i < kNumInputs; ++i) {
        const ge::DataType dtype = context->GetInputDataType(i);
        if (dtype != ge::DT_FLOAT) {
            OP_LOGE(node, "input %s dtype must be float32", kInputNames[i]);
            return ge::GRAPH_FAILED;
        }
    }

    // 3) declared output dtypes (pre-write holders) must be float32 when set
    for (size_t i = 0; i < kNumOutputs; ++i) {
        const ge::DataType dtype = context->GetOutputDataType(i);
        if (dtype != ge::DT_UNDEFINED && dtype != ge::DT_FLOAT) {
            OP_LOGE(node, "output %s dtype must be float32", kOutputNames[i]);
            return ge::GRAPH_FAILED;
        }
    }

    // 4) derive output dtypes: d_x<-x, d_h_prev/d_c_bar<-h_prev, d_r_bar_u_bar<-w_ru
    if (context->SetOutputDataType(kOutDX, context->GetInputDataType(kInX)) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(kOutDHPrev, context->GetInputDataType(kInHPrev)) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(kOutDCBar, context->GetInputDataType(kInHPrev)) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(kOutDRub, context->GetInputDataType(kInWRu)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(node, "failed to set output datatypes");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(GRUBlockCellGrad).InferDataType(InferDataTypeForGRUBlockCellGrad);
} // namespace ops

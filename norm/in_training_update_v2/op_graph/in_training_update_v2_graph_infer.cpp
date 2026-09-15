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
 * \file in_training_update_v2_graph_infer.cpp
 * \brief INTrainingUpdateV2 graph-mode data-type inference, plus the graph IR
 *        prototype translation unit for the REG_OP registration.
 *
 * dtype rules (design/InferShapeDtype.md, spec.yaml dtype_policy):
 *   y.dtype              = x.dtype        (float16 / float32)
 *   batch_mean.dtype     = float32        (constant)
 *   batch_variance.dtype = float32        (constant)
 *
 * This file is the sole translation unit that includes the prototype header, so
 * it also carries the compiled REG_OP(INTrainingUpdateV2) creator registration.
 */

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"

#include "in_training_update_v2_proto.h"

namespace ops {
static ge::graphStatus InferDataTypeForINTrainingUpdateV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForINTrainingUpdateV2");

    const ge::DataType xDataType = context->GetInputDataType(0);
    // y follows x.
    context->SetOutputDataType(0, xDataType);
    // batch_mean / batch_variance are always float32.
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForINTrainingUpdateV2");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(INTrainingUpdateV2).InferDataType(InferDataTypeForINTrainingUpdateV2);
} // namespace ops

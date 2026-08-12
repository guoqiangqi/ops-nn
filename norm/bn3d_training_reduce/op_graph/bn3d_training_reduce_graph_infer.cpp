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
 * \file bn3d_training_reduce_graph_infer.cpp
 * \brief bn3d_training_reduce operater graph infer resource
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr size_t IDX_0 = 0;
static constexpr size_t IDX_1 = 1;

// 两个输出恒 fp32，与输入 dtype 无关（fp16 / bf16 输入在内核内提升为 fp32 累加）。
static ge::graphStatus InferDataType4BN3DTrainingReduce(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4BN3DTrainingReduce");
    context->SetOutputDataType(IDX_0, ge::DT_FLOAT);
    context->SetOutputDataType(IDX_1, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4BN3DTrainingReduce");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(BN3DTrainingReduce).InferDataType(InferDataType4BN3DTrainingReduce);

} // namespace ops

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_bias_leaky_relu_graph_infer.cpp
 * \brief fused_bias_leaky_relu graph infer implementation
 */

#include "graph/operator.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferDataTypeFusedBiasLeakyRelu(gert::InferDataTypeContext* context) {
    // 输出y的dtype与输入x相同
    context->SetOutputDataType(IDX_0, context->GetInputDataType(IDX_0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(FusedBiasLeakyRelu)
    .InferDataType(InferDataTypeFusedBiasLeakyRelu);

} // namespace ops
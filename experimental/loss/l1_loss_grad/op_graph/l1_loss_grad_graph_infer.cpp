/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file l1_loss_grad_graph_infer.cpp
 * \brief L1LossGrad 算子 DataType 推导实现
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

// 输入 Tensor 的索引，根据 Proto 定义：0-grads, 1-predict, 2-label
static constexpr int64_t IDX_INPUT_PREDICT = 1;
static constexpr int64_t IDX_OUTPUT_Y = 0;

static ge::graphStatus InferDataTypeL1LossGrad(gert::InferDataTypeContext* context)
{
    // 输出数据类型跟随 predict（索引0）
    const ge::DataType dtype = context->GetInputDataType(IDX_INPUT_PREDICT);
    
    // 将输出 y 的数据类型设置为与输入一致
    context->SetOutputDataType(IDX_OUTPUT_Y, dtype);
    
    return GRAPH_SUCCESS;
}

// 注册 DataType 推导函数，注意算子名称 L1LossGrad 必须与 REG_OP 保持一致
IMPL_OP(L1LossGrad).InferDataType(InferDataTypeL1LossGrad);

} // namespace ops
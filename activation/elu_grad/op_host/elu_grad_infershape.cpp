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
 * \file elu_grad_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
static ge::graphStatus InferShape4EluGrad(gert::InferShapeContext* context)
{
  OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
  auto gradsShape = context->GetInputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, gradsShape);
  auto activationsShape = context->GetInputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, activationsShape);
  OP_CHECK_IF(*gradsShape != *activationsShape,
      OP_LOGE(context->GetNodeName(), "grads and activations shape should be same"),
      return ge::GRAPH_FAILED);

  auto yShape = context->GetOutputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
  *yShape = *gradsShape;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EluGrad).InferShape(InferShape4EluGrad);
}  // namespace ops

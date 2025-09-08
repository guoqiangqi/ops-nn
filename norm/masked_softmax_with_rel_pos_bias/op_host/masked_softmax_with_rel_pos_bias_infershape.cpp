/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file masked_softmax_with_rel_pos_bias.cc
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShapeMaskedSoftmaxWithRelPosBias(gert::InferShapeContext* context) {
  OP_LOGI(context->GetNodeName(), "Enter MaskedSoftmaxWithRelPosBias infershape impl.");
  // x shape
  const gert::Shape* x_shape = context->GetInputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

  // y shape
  gert::Shape* y_shape = context->GetOutputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
  *y_shape = *x_shape;
  OP_LOGI(context->GetNodeName(), "MaskedSoftmaxWithRelPosBias infershape end.");
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMaskedSoftmaxWithRelPosBias(gert::InferDataTypeContext* context) {
  OP_LOGI(context->GetNodeName(), "Enter MaskedSoftmaxWithRelPosBias infershape impl.");
  auto dtype = context->GetInputDataType(0);
  context->SetOutputDataType(0, dtype);

  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaskedSoftmaxWithRelPosBias).InferShape(InferShapeMaskedSoftmaxWithRelPosBias).InferDataType(InferDataTypeMaskedSoftmaxWithRelPosBias);

}  // namespace ops
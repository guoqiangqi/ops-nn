/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2025. All rights reserved.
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
 * \file scatter_nd_update_infershape.cpp
 * \brief ScatterNdUpdate InferShape RT2.0 implementation
 */


#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "log/log.h"
#include "op_log.h"

using namespace ge;
namespace ops {
static constexpr size_t SC_IN_VAR_IDX = 0;
static constexpr size_t SC_OUT_VAR_IDX = 0;

graphStatus InferDataType4ScatterNdUpdate(gert::InferDataTypeContext *context) {
  OP_LOGD(context->GetNodeName(), "InferDataType4ScatterNdUpdate enter");
  auto input_x_dtype = context->GetInputDataType(0);
  context->SetOutputDataType(0, input_x_dtype);
  OP_LOGD(context->GetNodeName(), "InferDataType4ScatterNdUpdate end");
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ScatterNdUpdate(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "Begin to do ScatterNdUpdate Infershape.");
  const gert::Shape* var_shape = context->GetInputShape(SC_IN_VAR_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, var_shape);

  gert::Shape* output_shape = context->GetOutputShape(SC_OUT_VAR_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

  if (Ops::Base::IsUnknownRank(*var_shape)) {
    OP_LOGD(context->GetNodeName(), "input shape is UnknownRank, set output shape to (-2, )");
    return Ops::Base::SetUnKnownShape(output_shape);
  }

  *output_shape = *var_shape;

  OP_LOGD(context->GetNodeName(), "output_shape = %s.", Ops::Base::ToString(*output_shape).c_str());
  OP_LOGD(context->GetNodeName(), "End to do ScatterNdUpdate Infershape.");

  return ge::GRAPH_SUCCESS;
}

// register infershape for ScatterNdUpdate op
IMPL_OP(ScatterNdUpdate).InferShape(InferShape4ScatterNdUpdate).InferDataType(InferDataType4ScatterNdUpdate);

}  // namespace ops

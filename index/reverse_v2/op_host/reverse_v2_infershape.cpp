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
 * \file reverse.cc
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
static constexpr size_t IN_X = 0;
static constexpr size_t IN_AXIS = 1;
static constexpr size_t OUT_Y = 0;

static ge::graphStatus CopyShapeInput2OutputWithIdxForReverseV2(
    gert::InferShapeContext* context, int64_t input_idx, int64_t output_idx)
{
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, in_shape);
    auto out_shape = context->GetOutputShape(output_idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
    *out_shape = *in_shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ReverseV2(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "begin to do InferShape4ReverseV2 with CopyShapeInput2OutputWithIdx");
  return CopyShapeInput2OutputWithIdxForReverseV2(context, IN_X, OUT_Y);
}

IMPL_OP_INFERSHAPE(ReverseV2).InferShape(InferShape4ReverseV2).InputsDataDependency({IN_AXIS});
}  // namespace ops

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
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
 * \file apply_adam_inershape.cpp
 * \brief
 */
#include "runtime_util.h"
#include "op_util.h"
using namespace ge;
using namespace gert;
using namespace std;

namespace ops {
static ge::graphStatus InferShape4ApplyAdam(gert::InferShapeContext* context) {
  constexpr size_t input_var_idx = 0;
  constexpr size_t input_m_idx = 1;
  constexpr size_t input_v_idx = 2;
  constexpr size_t output_var_idx = 0;
  constexpr size_t output_m_idx = 1;
  constexpr size_t output_v_idx = 2;
  OP_CHECK(CopyShapeInput2OutputWithIdx(context, input_var_idx, output_var_idx) != GRAPH_SUCCESS,
           VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context->GetNodeName(),
                                               ConcatString("elewise one ", input_var_idx, " error!")),
           return GRAPH_FAILED);

  OP_CHECK(
      CopyShapeInput2OutputWithIdx(context, input_m_idx, output_m_idx) != GRAPH_SUCCESS,
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context->GetNodeName(), ConcatString("elewise one ", input_m_idx, " error!")),
      return GRAPH_FAILED);

  return CopyShapeInput2OutputWithIdx(context, input_v_idx, output_v_idx);
}

IMPL_OP_INFERSHAPE(ApplyAdam).InferShape(InferShape4ApplyAdam);
}  // namespace ops

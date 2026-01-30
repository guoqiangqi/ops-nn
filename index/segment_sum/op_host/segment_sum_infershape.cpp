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
 * \file segment_sum.cc
 * \brief
 */
#include "op_util.h"
#include "log/log.h"
#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "util/math_util.h"

using namespace ge;
namespace ops {
static constexpr size_t INPUT_X_IDX = 0;
static constexpr size_t INPUT_SEGMENT_IDS_IDX = 1;
static constexpr size_t OUTPUT_IDX = 0;

// template <typename T>
// ge::graphStatus Infershape4SegmentSumWithTensor(const gert::InferShapeContext* context,
                                                // const gert::Tensor* segment_ids_tensor, gert::Shape* output_shape) {
  // OP_LOGD(context->GetNodeName(), "Begin to do InferShape4SegmentSum.");
  // int64_t first_axis_dims = 0;
  // const T* segment_ids_value = segment_ids_tensor->GetData<T>();
  // const size_t segment_ids_num = segment_ids_tensor->GetShapeSize();
  // for (size_t index = 0; index < segment_ids_num; index++) {
  //   first_axis_dims = first_axis_dims < segment_ids_value[index] ? segment_ids_value[index] : first_axis_dims;
  // }
  // first_axis_dims += 1;
  // output_shape->SetDim(0, first_axis_dims);
  // OP_LOGD(context->GetNodeName(), "output_shape = %s.", ToString(*output_shape).c_str());
  // OP_LOGD(context->GetNodeName(), "End to do InferShape4SegmentSum.");
//   return ge::GRAPH_SUCCESS;
// }

static ge::graphStatus InferShape4SegmentSum(gert::InferShapeContext* context) {
  // const gert::Shape* input_x_shape = context->GetInputShape(INPUT_X_IDX);
  // OPS_CHECK_NULL_WITH_CONTEXT(context, input_x_shape);
  // const gert::Tensor* segment_ids_tensor = context->GetInputTensor(INPUT_SEGMENT_IDS_IDX);
  // OPS_CHECK_NULL_WITH_CONTEXT(context, segment_ids_tensor);
  // gert::Shape* output_shape = context->GetOutputShape(OUTPUT_IDX);
  // OPS_CHECK_NULL_WITH_CONTEXT(context, output_shape);

//   if (IsUnknownRank(input_x_shape)) {
//     return SetUnknownRank(output_shape);
//   }

  // *output_shape = *input_x_shape;

  // ge::DataType segment_ids_dtype = segment_ids_tensor->GetDataType();
  // switch (segment_ids_dtype) {
  //   case ge::DT_INT32: {
  //     return Infershape4SegmentSumWithTensor<int32_t>(context, segment_ids_tensor, output_shape);
  //   }
  //   case ge::DT_INT64: {
  //     return Infershape4SegmentSumWithTensor<int64_t>(context, segment_ids_tensor, output_shape);
  //   }
  //   default:
  //     VECTOR_INFER_SHAPE_INNER_ERR_REPORT(
  //         context->GetNodeName(),
  //         GetInputDtypeNotSupportErrMsg("segment_ids", "[int32, int64]", ToString(segment_ids_dtype).c_str()));
  //     return ge::GRAPH_FAILED;
  // }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SegmentSum).InferShape(InferShape4SegmentSum).InputsDataDependency({INPUT_SEGMENT_IDS_IDX});
}  // namespace ops
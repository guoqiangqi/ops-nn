/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_example_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "common/inc/error_util.h"
#include "graph/utils/type_utils.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;
namespace ops {
constexpr size_t INDEX_LEFT_MATRIX = 0;
constexpr size_t INDEX_RIGHT_MATRIX = 1;
constexpr size_t INDEX_WEIGHT_MATRIX = 2;
constexpr int LENS_TWO = 2;

static ge::graphStatus AdaptiveAvgPool2dAssistMatrixInferShapeImpl(const gert::Tensor* input_size_tensor,
                                                                   const int64_t* output_size_data,
                                                                   gert::Shape* left_matrix_shape,
                                                                   gert::Shape* right_matrix_shape,
                                                                   gert::Shape* weight_matrix_shape) {
  // get input input_size data
  auto input_size_dims = static_cast<int64_t>(input_size_tensor->GetShapeSize());
  OP_LOGD("AdaptiveAvgPool2dAssistMatrix", "input_size_dims = %ld", input_size_dims);
  if (input_size_dims < LENS_TWO) {
    return ge::GRAPH_FAILED;
  }
  const int64_t* input_size_data = input_size_tensor->GetData<int64_t>();

  int64_t i_size_h = input_size_data[input_size_dims - 2];
  int64_t i_size_w = input_size_data[input_size_dims - 1];
  int64_t o_size_h = output_size_data[0];
  int64_t o_size_w = output_size_data[1];
  OP_LOGD("AdaptiveAvgPool2dAssistMatrix", "i_size_h = %ld", i_size_h);
  OP_LOGD("AdaptiveAvgPool2dAssistMatrix", "i_size_w = %ld", i_size_w);
  OP_LOGD("AdaptiveAvgPool2dAssistMatrix", "o_size_h = %ld", o_size_h);
  OP_LOGD("AdaptiveAvgPool2dAssistMatrix", "o_size_w = %ld", o_size_w);
  left_matrix_shape->SetDimNum(0);
  left_matrix_shape->AppendDim(o_size_h);
  left_matrix_shape->AppendDim(i_size_h);

  right_matrix_shape->SetDimNum(0);
  right_matrix_shape->AppendDim(i_size_w);
  right_matrix_shape->AppendDim(o_size_w);

  weight_matrix_shape->SetDimNum(0);
  weight_matrix_shape->AppendDim(o_size_h);
  weight_matrix_shape->AppendDim(o_size_w);

  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4AdaptiveAvgPool2dAssistMatrix(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "runtime2.0 AdaptiveAvgPool2dAssistMatrix infershape running");
  const gert::Tensor* input_size_tensor = context->GetInputTensor(0);
  gert::Shape* left_matrix_shape = context->GetOutputShape(INDEX_LEFT_MATRIX);
  OPS_CHECK_NULL_WITH_CONTEXT(context, left_matrix_shape);
  gert::Shape* right_matrix_shape = context->GetOutputShape(INDEX_RIGHT_MATRIX);
  OPS_CHECK_NULL_WITH_CONTEXT(context, right_matrix_shape);
  gert::Shape* weight_matrix_shape = context->GetOutputShape(INDEX_WEIGHT_MATRIX);
  OPS_CHECK_NULL_WITH_CONTEXT(context, weight_matrix_shape);
  const gert::RuntimeAttrs* attrs = context->GetAttrs();
  OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
  // get attr output_size data
  const gert::ContinuousVector* output_size_ptr = attrs->GetAttrPointer<gert::ContinuousVector>(0);
  int64_t output_size_num = output_size_ptr->GetSize();
  OP_CHECK_IF(
      output_size_num != LENS_TWO,
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(
          context->GetNodeName(), ConcatString("Length of Attr [output_size] must be 2, but get ", output_size_num)),
      return ge::GRAPH_FAILED);
  const int64_t* output_size_data = reinterpret_cast<const int64_t*>(output_size_ptr->GetData());

  OP_CHECK_IF(
      ge::GRAPH_SUCCESS != AdaptiveAvgPool2dAssistMatrixInferShapeImpl(input_size_tensor, output_size_data,
                                                                       left_matrix_shape, right_matrix_shape,
                                                                       weight_matrix_shape),
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context->GetNodeName(), "Do AdaptiveAvgPool2dAssistMatrixInfershape failed."),
      return ge::GRAPH_FAILED);

  OP_LOGD(context->GetNodeName(), "runtime2.0 AdaptiveAvgPool2dAssistMatrix infershape run success.");
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAdaptiveAvgPool2dAssistMatrix(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(INDEX_LEFT_MATRIX, ge::DT_FLOAT);
  context->SetOutputDataType(INDEX_RIGHT_MATRIX, ge::DT_FLOAT);
  context->SetOutputDataType(INDEX_WEIGHT_MATRIX, ge::DT_FLOAT);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdaptiveAvgPool2dAssistMatrix)
  .InferShape(InferShape4AdaptiveAvgPool2dAssistMatrix)
  .InputsDataDependency({0})
  .InferDataType(InferDataTypeAdaptiveAvgPool2dAssistMatrix);
}  // namespace ops

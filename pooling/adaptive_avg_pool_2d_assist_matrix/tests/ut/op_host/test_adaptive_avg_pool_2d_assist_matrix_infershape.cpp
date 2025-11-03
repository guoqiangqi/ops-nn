/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "../../../op_graph/adaptive_avg_pool_2d_assist_matrix_proto.h"

using namespace ge;
using namespace op;
using namespace ut_util;

class AdaptiveAvgPool2dAssistMatrixInferShapeTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "AdaptiveAvgPool2dAssistMatrix InferShape Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "AdaptiveAvgPool2dAssistMatrix InferShape Test TearDown" << std::endl;
  }
};

TEST_F(AdaptiveAvgPool2dAssistMatrixInferShapeTest, adaptive_avg_pool_2d_assist_matrix_infershape_test1) {
  ge::op::AdaptiveAvgPool2dAssistMatrix op;

  ge::Tensor constTensor;
  ge::TensorDesc constDesc(ge::Shape({4}), ge::FORMAT_ND, ge::DT_INT64);
  constDesc.SetSize(4 * sizeof(int64_t));
  constTensor.SetTensorDesc(constDesc);
  int64_t constData[4] = {1, 1, 5, 5};
  constTensor.SetData((uint8_t*)constData, 4 * sizeof(int64_t));
  auto input_size = ge::op::Constant().set_attr_value(constTensor);

  op.set_input_input_size(input_size);

  op.UpdateInputDesc("input_size", create_desc_with_ori({4}, ge::DT_INT64, ge::FORMAT_ND, {4}, ge::FORMAT_ND));
  op.SetAttr("output_size", {3, 3});

  std::vector<int64_t> expected_left_matrix_shape = {3, 5};
  std::vector<int64_t> expected_right_matrix_shape = {5, 3};
  std::vector<int64_t> expected_weight_matrix_shape = {3, 3};

  Runtime2TestParam param{{"output_size"}, {true}, {}};
  EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
  auto left_matrix_desc = op.GetOutputDesc("left_matrix");
  auto right_matrix_desc = op.GetOutputDesc("right_matrix");
  auto weight_matrix_desc = op.GetOutputDesc("weight_matrix");
  EXPECT_EQ(left_matrix_desc.GetShape().GetDims(), expected_left_matrix_shape);
  EXPECT_EQ(right_matrix_desc.GetShape().GetDims(), expected_right_matrix_shape);
  EXPECT_EQ(weight_matrix_desc.GetShape().GetDims(), expected_weight_matrix_shape);
}

TEST_F(AdaptiveAvgPool2dAssistMatrixInferShapeTest, adaptive_avg_pool_2d_assist_matrix_infershape_test2) {
  ge::op::AdaptiveAvgPool2dAssistMatrix op;

  ge::Tensor constTensor;
  ge::TensorDesc constDesc(ge::Shape({4}), ge::FORMAT_ND, ge::DT_INT64);
  constDesc.SetSize(4 * sizeof(int64_t));
  constTensor.SetTensorDesc(constDesc);
  int64_t constData[4] = {10, 1, 4, 5};
  constTensor.SetData((uint8_t*)constData, 4 * sizeof(int64_t));
  auto input_size = ge::op::Constant().set_attr_value(constTensor);

  op.set_input_input_size(input_size);

  op.UpdateInputDesc("input_size", create_desc_with_ori({4}, ge::DT_INT64, ge::FORMAT_ND, {4}, ge::FORMAT_ND));
  op.SetAttr("output_size", {3, 4});

  std::vector<int64_t> expected_left_matrix_shape = {3, 4};
  std::vector<int64_t> expected_right_matrix_shape = {5, 4};
  std::vector<int64_t> expected_weight_matrix_shape = {3, 4};

  Runtime2TestParam param{{"output_size"}, {true}, {}};
  EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
  auto left_matrix_desc = op.GetOutputDesc("left_matrix");
  auto right_matrix_desc = op.GetOutputDesc("right_matrix");
  auto weight_matrix_desc = op.GetOutputDesc("weight_matrix");
  EXPECT_EQ(left_matrix_desc.GetShape().GetDims(), expected_left_matrix_shape);
  EXPECT_EQ(right_matrix_desc.GetShape().GetDims(), expected_right_matrix_shape);
  EXPECT_EQ(weight_matrix_desc.GetShape().GetDims(), expected_weight_matrix_shape);
}

TEST_F(AdaptiveAvgPool2dAssistMatrixInferShapeTest, adaptive_avg_pool_2d_assist_matrix_inferdtype_test3) {
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveAvgPool2dAssistMatrix"), nullptr);
  auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AdaptiveAvgPool2dAssistMatrix")->infer_datatype;

  if (data_type_func != nullptr) {
    ge::DataType input_size = ge::DT_INT64;
    ge::DataType output_left_matrix = ge::DT_FLOAT;
    ge::DataType output_right_matrix = ge::DT_FLOAT;
    ge::DataType output_weight_matrix = ge::DT_FLOAT;
    auto context_holder = gert::InferDataTypeContextFaker()
        .IrInputNum(1)
        .NodeIoNum(1, 3)
        .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputDataTypes({&input_size})
        .OutputDataTypes({&output_left_matrix, &output_right_matrix, &output_weight_matrix})
        .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(context->GetInputDataType(0), input_size);
    EXPECT_EQ(context->GetOutputDataType(0), output_left_matrix);
    EXPECT_EQ(context->GetOutputDataType(1), output_right_matrix);
    EXPECT_EQ(context->GetOutputDataType(2), output_weight_matrix);
  }
}
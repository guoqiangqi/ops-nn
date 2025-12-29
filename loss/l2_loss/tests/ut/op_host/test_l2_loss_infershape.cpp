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
#include <iostream>
#include "array_ops.h"
#include "common/utils/ut_op_common.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph_dsl/graph_dsl.h"
#include "matrix_calculation_ops.h"
#include "op_proto_test_util.h"
#include "util/util.h"

using namespace ge;

class L2LossTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "L2LossTest SetUp" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "L2LossTest TearDown" << std::endl;
    }
};

TEST_F(L2LossTest, L2Loss_infershape1) {
  ge::op::L2Loss op;
  std::vector<std::pair<int64_t,int64_t>> shape_range = {{1, 16},{1, 16}};

  auto tensor_desc = create_desc_shape_range({-1, -1},
                                           ge::DT_FLOAT16, ge::FORMAT_ND,
                                           {16, 16},
                                           ge::FORMAT_ND, shape_range);

  op.UpdateInputDesc("x", tensor_desc);

  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  auto output_desc = op.GetOutputDescByName("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);

  std::vector<int64_t> expected_output_shape = {};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  Runtime2TestParam param;
  EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
  auto output0_desc = op.GetOutputDescByName("y");
  EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

static ge::Operator BuildGraph4InferAxisType(const std::initializer_list<int64_t>& dims, const ge::Format& format,
                                             const ge::DataType& dataType) {
  COMPUTE_GRAPH(g1, "ut_test_graph") {
    CHAIN(NODE(OP(L2Loss))->NODE(NetOutput()));
    CHAIN(NODE(OP(Data, "data").TensorDesc(format, dataType, dims))->EDGE(0, 0)->NODE("L2Loss"));
  };
  InferShapeAndType4GraphInProtoUT(g1);

  auto node1 = g1->FindNode("L2Loss");
  EXPECT_NE(node1, nullptr);
  return ge::OpDescUtils::CreateOperatorFromNode(node1);
}

TEST_F(L2LossTest, infer_axis_type_with_input_is_scala) {
  auto op = BuildGraph4InferAxisType({}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("L2Loss");
  EXPECT_NE(infer_func, nullptr);
  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(L2LossTest, infer_axis_type_with_input_has_unknown_rank) {
  auto op = BuildGraph4InferAxisType({-2, }, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("L2Loss");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(L2LossTest, infer_axis_type_with_input_dim_num_equals_3) {
  auto op = BuildGraph4InferAxisType({16, 16, 8}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("L2Loss");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::REDUCESUM)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::REDUCESUM)
      .AddInputCutInfo({0, {1}})
      .AddOutputCutInfo({0, {}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::REDUCESUM)
      .AddInputCutInfo({0, {2}})
      .AddOutputCutInfo({0, {}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}


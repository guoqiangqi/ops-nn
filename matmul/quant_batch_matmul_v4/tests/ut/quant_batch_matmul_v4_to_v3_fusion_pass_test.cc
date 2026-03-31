/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file quant_batch_matmul_v4_to_v3_fusion_pass_test.cc
 * \brief test for quant_batch_matmul_v4_to_v3_fusion_pass
 */

#include "quant_batch_matmul_v4_to_v3_fusion_pass.h"

#include <gtest/gtest.h>

#include "graph/compute_graph.h"
#include "graph/node.h"
#include "graph/op_desc.h"
#include "graph/utils/graph_utils.h"

namespace ge {
namespace {
class QuantBatchMatmulV4ToV3FusionPassTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, TestPatterns) {
  QuantBatchMatmulV4ToV3FusionPass pass;
  auto patterns = pass.Patterns();

  EXPECT_FALSE(patterns.empty());
  EXPECT_GE(patterns.size(), 1);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, TestGetV4InputIdx) {
  QuantBatchMatmulV4ToV3FusionPass pass;

  EXPECT_EQ(pass.GetV4InputIdx(0), 0);
  EXPECT_EQ(pass.GetV4InputIdx(1), 1);
  EXPECT_EQ(pass.GetV4InputIdx(2), 4);
  EXPECT_EQ(pass.GetV4InputIdx(3), 7);
  EXPECT_EQ(pass.GetV4InputIdx(4), 2);
  EXPECT_EQ(pass.GetV4InputIdx(5), 3);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, TestMeetRequirements_V4Supported) {
  QuantBatchMatmulV4ToV3FusionPass pass;

  auto graph = std::make_shared<ComputeGraph>("test_graph");
  auto op_desc = std::make_shared<OpDesc>("quant_batch_matmul_v4", "QuantBatchMatmulV4");

  GeTensorDesc x1_desc(GeShape({16, 32}), ge::FORMAT_ND, ge::DT_INT8);
  GeTensorDesc x2_desc(GeShape({32, 64}), ge::FORMAT_ND, ge::DT_INT8);
  GeTensorDesc x1_scale_desc(GeShape({16}), ge::FORMAT_ND, ge::DT_FLOAT);
  GeTensorDesc x2_scale_desc(GeShape({32}), ge::FORMAT_ND, ge::DT_FLOAT);
  GeTensorDesc output_desc(GeShape({16, 64}), ge::FORMAT_ND, ge::DT_BF16);

  op_desc->AddInputDesc(x1_desc);
  op_desc->AddInputDesc(x2_desc);
  op_desc->AddInputDesc("x1_zero_point", x1_scale_desc);
  op_desc->AddInputDesc("x1_scale", x1_scale_desc);
  op_desc->AddInputDesc("x2_scale", x2_scale_desc);
  op_desc->AddInputDesc("x2_zero_point", x2_scale_desc);
  op_desc->AddInputDesc("y_scale", x1_scale_desc);
  op
_desc->AddInputDesc("y_zero_point", x1_scale_desc);
  op_desc->AddOutputDesc(output_desc);

  auto node = graph->AddNode(op_desc);

  auto match_result = std::make_unique<MatchResult>();
  match_result->AddCapturedNode(node);

  bool result = pass.MeetRequirements(match_result);
  EXPECT_TRUE(result);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, TestMeetRequirements_V4NotSupported_FP8) {
  QuantBatchMatmulV4ToV3FusionPass pass;

  auto graph = std::make_shared<ComputeGraph>("test_graph");
  auto op_desc = std::make_shared<OpDesc>("quant_batch_matmul_v4", "QuantBatchMatmulV4");

  GeTensorDesc x1_desc(GeShape({16, 32}), ge::FORMAT_ND, ge::DT_FLOAT8_E4M3FN);
  GeTensorDesc x2_desc(GeShape({32, 64}), ge::FORMAT_ND, ge::DT_FLOAT4_E2M1);
  GeTensorDesc output_desc(GeShape({16, 64}), ge::FORMAT_ND, ge::DT_BF16);

  op_desc->AddInputDesc(x1_desc);
  op_desc->AddInputDesc(x2_desc);
  op_desc->AddInputDesc("x1_zero_point", x1_desc);
  op_desc->AddInputDesc("x1_scale", x1_desc);
  op_desc->AddInputDesc("x2_scale", x1_desc);
  op_desc->AddInputDesc("x2_zero_point", x1_desc);
  op_desc->AddInputDesc("y_scale", x1_desc);
  op_desc->AddInputDesc("y_zero_point", x1_desc);
  op_desc->AddOutputDesc(output_desc);

  auto node = graph->AddNode(op_desc);

  auto match_result = std::make_unique<MatchResult>();
  match_result->AddCapturedNode(node);

  bool result = pass.MeetRequirements(match_result);
  EXPECT_FALSE(result);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, TestMeetRequirements_A8W8GB) {
  QuantBatchMatmulV4ToV3FusionPass pass;

  auto graph = std::make_shared<ComputeGraph>("test_graph");
  auto op_desc = std::make_shared<OpDesc>("quant_batch_matmul_v4", "QuantBatchMatmulV4");

  GeTensorDesc x1_desc(GeShape({16, 32}), ge::FORMAT_ND, ge::DT_INT8);
  GeTensorDesc x2_desc(GeShape({32, 64}), ge::FORMAT_ND, ge::DT_INT8);
  GeTensorDesc x1_scale_desc(GeShape({16}), ge::FORMAT_ND, ge::DT_FLOAT);
  GeTensorDesc x2_scale_desc(GeShape({32}), ge::FORMAT_ND, ge::DT_FLOAT);
  GeTensorDesc output_desc(GeShape({16, 64}), ge::FORMAT_ND, ge::DT_BF16);

  op_desc->AddInputDesc(x1_desc);
  op_desc->AddInputDesc(x2_desc);
  op_desc->AddInputDesc("x1_zero_point", x1_scale_desc);
  op_desc->AddInputDesc("x1_scale", x1_scale_desc);
  op_desc->AddInputDesc("x2_scale", x2_scale_desc);
  op_desc->AddInputDesc("x2_zero_point", x2_scale_desc);
  op_desc->AddInputDesc("y_scale", x1_scale_desc);
  op_desc->AddInputDesc("y_zero_point", x1_scale_desc);
  op_desc->AddOutputDesc(output_desc);

  auto node = graph->AddNode(op_desc);

  auto match_result = std::make_unique<MatchResult>();
  match_result->AddCapturedNode(node);

  bool result = pass.MeetRequirements(match_result);
  EXPECT_FALSE(result);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, TestReplacement) {
  QuantBatchMatmulV4ToV3FusionPass pass;

  auto graph = std::make_shared<ComputeGraph>("test_graph");
  auto op_desc = std::make_shared<OpDesc>("quant_batch_matmul_v4", "QuantBatchMatmulV4");

  GeTensorDesc x1_desc(GeShape({16, 32}), ge::FORMAT_ND, ge::DT_INT8);
  GeTensorDesc x2_desc(GeShape({32, 64}), ge::FORMAT_ND, ge::DT_INT8);
  GeTensorDesc scale_desc(GeShape({16}), ge::FORMAT_ND, ge::DT_FLOAT);
  GeTensorDesc output_desc(GeShape({16, 64}), ge::FORMAT_ND, ge::DT_BF16);

  for (int i = 0; i < 8; ++i) {
    op_desc->AddInputDesc(scale_desc);
  }
  op_desc->AddOutputDesc(output_desc);

  op_desc->SetAttr("transpose_x1", false);
  op_desc->SetAttr("transpose_x2", false);

  auto node = graph->AddNode(op_desc);

  auto match_result = std::make_unique<MatchResult>();
  match_result->AddCapturedNode(node);

  auto replacement_graph = pass.Replacement(match_result);
  EXPECT_NE(replacement_graph, nullptr);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, TestReplacement_NullNode) {
  QuantBatchMatmulV4ToV3FusionPass pass;

  auto match_result = std::make_unique<MatchResult>();
  match_result->AddCapturedNode(nullptr);

  auto replacement_graph = pass.Replacement(match_result);
  EXPECT_EQ(replacement_graph, nullptr);
}
}
}

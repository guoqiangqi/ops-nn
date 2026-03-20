/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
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

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "../../../op_graph/fusion_pass/weight_quant_batch_matmul_v2_transpose_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

class WeightQuantBatchMatmulV2TransposeFusionPassTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    // Set platform info for l0c2out support
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.str_info.short_soc_version = "soc_version";
    optiCompilationInfo.soc_version = "soc_version";
    fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
  }

  static void TearDownTestCase() {
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
  }
};

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_x_transpose) {
  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_x_transpose");

  // Create input nodes
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  // Note: ES graph builder will handle constant data internally

  // Create transpose_x node
  auto transpose_x = es::Transpose(data_x, perm_tensor);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(transpose_x, data_weight, data_scale, data_offset);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose_x was eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_weight_transpose) {
  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_weight_transpose");

  // Create input nodes
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);

  // Create transpose_w node
  auto transpose_w = es::Transpose(data_weight, perm_tensor);

  // Create transpose_s node
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s, transpose_o);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose nodes were eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_x_weight_transpose) {
  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_x_weight_transpose");

  // Create input nodes
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);

  // Create transpose_x node
  auto transpose_x = es::Transpose(data_x, perm_tensor);

  // Create transpose_w node
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(transpose_x, transpose_w, transpose_s, transpose_o);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose nodes were eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_weight_transpose_antiquant_reshape) {
  int64_t m = 32;
  int64_t k = 128;
  int64_t n = 256;

  auto x_ori_shape = std::vector<int64_t>({m, k});
  auto weight_ori_shape = std::vector<int64_t>({n, k});
  auto scale_ori_shape = std::vector<int64_t>({n, 1});
  auto offset_ori_shape = std::vector<int64_t>({n, 1});

  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_weight_transpose_antiquant_reshape");

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose_w node
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create reshape for scale
  auto reshape_shape_scale = std::vector<int64_t>({1, n});
  auto reshape_tensor_scale = graph_builder.CreateConst(std::vector<int32_t>({1, n}), reshape_shape_scale, DT_INT32, FORMAT_ND);
  auto reshape_scale = es::Reshape(data_scale, reshape_tensor_scale);

  // Create reshape for offset
  auto reshape_tensor_offset = graph_builder.CreateConst(std::vector<int32_t>({1, n}), reshape_shape_scale, DT_INT32, FORMAT_ND);
  auto reshape_offset = es::Reshape(data_offset, reshape_tensor_offset);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, reshape_scale, reshape_offset);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose and reshape nodes were eliminated
  bool find_transpose_or_reshape = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose" || type == "Reshape") {
      find_transpose_or_reshape = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose_or_reshape, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_weight_nz_transpose) {
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});

  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_weight_nz_transpose");

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, (NZ format)
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s, transpose_o);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set platform info for NZ format support
  fe::PlatformInfo platformInfo;
  fe::OptionalInfo optiCompilationInfo;
  platformInfo.soc_info.ai_core_cnt = 64;
  platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_ub2out"] = {"float16"};
  platformInfo.str_info.short_soc_version = "soc_version";
  optiCompilationInfo.soc_version = "soc_version";
  fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeNZFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose nodes were eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);

    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
}

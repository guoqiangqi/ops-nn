/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

  static void InferShapeForTest(
      DataType x_dtype,
      Shape& shape_x, Shape& shape_weight, Shape& shape_scale, Shape* shape_offset, Shape* shape_bias, 
      es::EsTensorHolder& data_x, es::EsTensorHolder& data_weight,
      es::EsTensorHolder& data_scale, es::EsTensorHolder* data_offset, es::EsTensorHolder* data_bias,
      es::EsTensorHolder* transpose_x = nullptr,
      es::EsTensorHolder* transpose_w = nullptr,
      es::EsTensorHolder* transpose_s = nullptr,
      es::EsTensorHolder* transpose_o = nullptr,
      es::EsTensorHolder* weight_quant = nullptr) {
    // data_x - always set both dtype and shape
    TensorDesc data_x_output_desc;
    data_x.GetProducer()->GetOutputDesc(0, data_x_output_desc);
    data_x_output_desc.SetDataType(x_dtype);
    data_x_output_desc.SetShape(shape_x);
    data_x.GetProducer()->UpdateOutputDesc(0, data_x_output_desc);

    // data_weight
    TensorDesc data_weight_output_desc;
    data_weight.GetProducer()->GetOutputDesc(0, data_weight_output_desc);
    data_weight_output_desc.SetDataType(DT_INT8);
    data_weight_output_desc.SetShape(shape_weight);
    data_weight.GetProducer()->UpdateOutputDesc(0, data_weight_output_desc);

    // data_scale
    TensorDesc data_scale_output_desc;
    data_scale.GetProducer()->GetOutputDesc(0, data_scale_output_desc);
    data_scale_output_desc.SetDataType(DT_BF16);
    data_scale_output_desc.SetShape(shape_scale);
    data_scale.GetProducer()->UpdateOutputDesc(0, data_scale_output_desc);

    // data_offset
    if (data_offset != nullptr) {
      TensorDesc data_offset_output_desc;
      data_offset->GetProducer()->GetOutputDesc(0, data_offset_output_desc);
      data_offset_output_desc.SetDataType(DT_BF16);
      data_offset_output_desc.SetShape(*shape_offset);
      data_offset->GetProducer()->UpdateOutputDesc(0, data_offset_output_desc);
    }

    if (data_bias != nullptr) {
      TensorDesc data_bias_output_desc;
      data_bias->GetProducer()->GetOutputDesc(0, data_bias_output_desc);
      data_bias_output_desc.SetDataType(DT_FLOAT);
      data_bias_output_desc.SetShape(*shape_bias);
      data_bias->GetProducer()->UpdateOutputDesc(0, data_bias_output_desc);
    }

    // transpose_x (optional)
    if (transpose_x != nullptr) {
      TensorDesc transpose_x_input_0_desc;
      transpose_x->GetProducer()->GetInputDesc(0, transpose_x_input_0_desc);
      transpose_x_input_0_desc.SetDataType(x_dtype);
      transpose_x_input_0_desc.SetShape(shape_x);
      transpose_x->GetProducer()->UpdateInputDesc(0, transpose_x_input_0_desc);
      TensorDesc transpose_x_output_desc;
      transpose_x->GetProducer()->UpdateOutputDesc(0, transpose_x_output_desc);
      transpose_x_output_desc.SetDataType(x_dtype);
      transpose_x_output_desc.SetShape(shape_x);
      transpose_x->GetProducer()->UpdateOutputDesc(0, transpose_x_output_desc);
    }

    // transpose_w (optional)
    if (transpose_w != nullptr) {
      TensorDesc transpose_w_input_0_desc;
      transpose_w->GetProducer()->GetInputDesc(0, transpose_w_input_0_desc);
      transpose_w_input_0_desc.SetDataType(DT_INT8);
      transpose_w_input_0_desc.SetShape(shape_weight);
      transpose_w->GetProducer()->UpdateInputDesc(0, transpose_w_input_0_desc);
      TensorDesc transpose_w_output_desc;
      transpose_w->GetProducer()->UpdateOutputDesc(0, transpose_w_output_desc);
      transpose_w_output_desc.SetDataType(DT_INT8);
      transpose_w_output_desc.SetShape(shape_weight);
      transpose_w->GetProducer()->UpdateOutputDesc(0, transpose_w_output_desc);
    }

    // transpose_s (optional)
    if (transpose_s != nullptr) {
      TensorDesc transpose_s_input_0_desc;
      transpose_s->GetProducer()->GetInputDesc(0, transpose_s_input_0_desc);
      transpose_s_input_0_desc.SetDataType(DT_BF16);
      transpose_s_input_0_desc.SetShape(shape_scale);
      transpose_s->GetProducer()->UpdateInputDesc(0, transpose_s_input_0_desc);
      TensorDesc transpose_s_output_desc;
      transpose_s->GetProducer()->UpdateOutputDesc(0, transpose_s_output_desc);
      transpose_s_output_desc.SetDataType(DT_BF16);
      transpose_s_output_desc.SetShape(shape_scale);
      transpose_s->GetProducer()->UpdateOutputDesc(0, transpose_s_output_desc);
    }

    // transpose_o (optional)
    if (transpose_o != nullptr) {
      TensorDesc transpose_o_input_0_desc;
      transpose_o->GetProducer()->GetInputDesc(0, transpose_o_input_0_desc);
      transpose_o_input_0_desc.SetDataType(DT_BF16);
      transpose_o_input_0_desc.SetShape(*shape_offset);
      transpose_o->GetProducer()->UpdateInputDesc(0, transpose_o_input_0_desc);
      TensorDesc transpose_o_output_desc;
      transpose_o->GetProducer()->UpdateOutputDesc(0, transpose_o_output_desc);
      transpose_o_output_desc.SetDataType(DT_BF16);
      transpose_o_output_desc.SetShape(*shape_offset);
      transpose_o->GetProducer()->UpdateOutputDesc(0, transpose_o_output_desc);
    }

    // weight_quant (optional - for tests that don't have this node)
    if (weight_quant != nullptr) {
      // weight_quant input 0
      TensorDesc weight_quant_input_0_desc;
      weight_quant->GetProducer()->GetInputDesc(0, weight_quant_input_0_desc);
      weight_quant_input_0_desc.SetDataType(x_dtype);
      weight_quant_input_0_desc.SetShape(shape_x);
      weight_quant->GetProducer()->UpdateInputDesc(0, weight_quant_input_0_desc);

      // weight_quant input 1
      TensorDesc weight_quant_input_1_desc;
      weight_quant->GetProducer()->GetInputDesc(1, weight_quant_input_1_desc);
      weight_quant_input_1_desc.SetDataType(DT_INT8);
      weight_quant_input_1_desc.SetShape(shape_weight);
      weight_quant->GetProducer()->UpdateInputDesc(1, weight_quant_input_1_desc);

      // weight_quant input 2
      TensorDesc weight_quant_input_2_desc;
      weight_quant->GetProducer()->GetInputDesc(2, weight_quant_input_2_desc);
      weight_quant_input_2_desc.SetDataType(DT_BF16);
      weight_quant_input_2_desc.SetShape(shape_scale);
      weight_quant->GetProducer()->UpdateInputDesc(2, weight_quant_input_2_desc);

      // weight_quant input 3
      if (data_offset != nullptr) {
        TensorDesc weight_quant_input_3_desc;
        weight_quant->GetProducer()->GetInputDesc(3, weight_quant_input_3_desc);
        weight_quant_input_3_desc.SetDataType(DT_BF16);
        weight_quant_input_3_desc.SetShape(*shape_offset);
        weight_quant->GetProducer()->UpdateInputDesc(3, weight_quant_input_3_desc);
      }

      // weight_quant input 6
      if (data_bias != nullptr) {
        TensorDesc weight_quant_input_6_desc;
        weight_quant->GetProducer()->GetInputDesc(6, weight_quant_input_6_desc);
        weight_quant_input_6_desc.SetDataType(DT_FLOAT);
        weight_quant_input_6_desc.SetShape(*shape_bias);
        weight_quant->GetProducer()->UpdateInputDesc(6, weight_quant_input_6_desc);
      }

      // weight_quant output - always set both dtype and shape
      TensorDesc weight_quant_output_desc;
      weight_quant->GetProducer()->GetOutputDesc(0, weight_quant_output_desc);
      weight_quant_output_desc.SetDataType(x_dtype);
      weight_quant_output_desc.SetShape(shape_x);
      weight_quant->GetProducer()->UpdateOutputDesc(0, weight_quant_output_desc);
    }
  }
};

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_x_transpose) {
  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_x_transpose");

  // Create input nodes
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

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
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);
  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});
  // Set node shapes manually
  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset, nullptr,
                  data_x, data_weight, data_scale, &data_offset, nullptr,
                  &transpose_x,  // transpose_x
                  nullptr,       // transpose_w
                  nullptr,       // transpose_s
                  nullptr,       // transpose_o
                  &weight_quant);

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
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose_w node
  auto perm_shape_w = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_shape_s = std::vector<int64_t>({2});
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_s, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_shape_o = std::vector<int64_t>({2});
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_o, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s, transpose_o);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset, nullptr,
                  data_x, data_weight, data_scale, &data_offset, nullptr,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  &transpose_o,  // transpose_o
                  &weight_quant);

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
  
  // Create transpose_x node
  auto perm_shape_x = std::vector<int64_t>({2});
  auto perm_tensor_x = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_x, DT_INT32, FORMAT_ND);
  auto transpose_x = es::Transpose(data_x, perm_tensor_x);

  // Create transpose_w node
  auto perm_shape_w = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_shape_s = std::vector<int64_t>({2});
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_s, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_shape_o = std::vector<int64_t>({2});
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_o, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(transpose_x, transpose_w, transpose_s, transpose_o);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset, nullptr,
                  data_x, data_weight, data_scale, &data_offset, nullptr,
                  &transpose_x,  // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  &transpose_o,  // transpose_o
                  &weight_quant);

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
  auto perm_shape_w = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create reshape for scale
  auto reshape_shape_scale = std::vector<int64_t>({1, n});
  auto reshape_tensor_scale = graph_builder.CreateConst(std::vector<int32_t>({1, n}), reshape_shape_scale, DT_INT32, FORMAT_ND);
  auto reshape_scale = es::Reshape(data_scale, reshape_tensor_scale);

  // Create reshape for offset
  auto perm_shape_o = std::vector<int64_t>({2});
  auto reshape_tensor_offset = graph_builder.CreateConst(std::vector<int32_t>({1, n}), perm_shape_o, DT_INT32, FORMAT_ND);
  auto reshape_offset = es::Reshape(data_offset, reshape_tensor_offset);

  // Create WeightQuantBatchBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, reshape_scale, reshape_offset);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set basic node shapes to avoid dimension 0 error
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset, nullptr,
                  data_x, data_weight, data_scale, &data_offset, nullptr,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  nullptr,       // transpose_s (uses reshape)
                  nullptr,       // transpose_o (uses reshape)
                  &weight_quant);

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
  auto perm_shape_w = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_shape_s = std::vector<int64_t>({2});
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_s, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_shape_o = std::vector<int64_t>({2});
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_o, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, (NZ format)
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s, transpose_o);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset, nullptr,
                  data_x, data_weight, data_scale, &data_offset, nullptr,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  &transpose_o,  // transpose_o
                  &weight_quant);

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

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_without_offset) {
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});

  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_without_offset");

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);

  // Create transpose permutation
  auto perm_shape_w = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_shape_s = std::vector<int64_t>({2});
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_s, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, (NZ format)
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, nullptr, nullptr,
                  data_x, data_weight, data_scale, nullptr, nullptr,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  nullptr,  // transpose_o
                  &weight_quant);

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

  fe::PlatformInfoManager::Instance().platform_info_map_.clear();
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_bias) {
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto bias_ori_shape = std::vector<int64_t>({-1, -1});

  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_bias");

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_bias = graph_builder.CreateInput(3, "bias", DT_FLOAT, FORMAT_ND, bias_ori_shape);

  // Create transpose permutation
  auto perm_shape_w = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_shape_s = std::vector<int64_t>({2});
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_s, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, (NZ format)
  auto weight_quant =
      es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s, nullptr, nullptr, nullptr, data_bias);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_bias(bias_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, nullptr, &shape_bias,
                  data_x, data_weight, data_scale, nullptr, &data_bias,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  nullptr,  // transpose_o
                  &weight_quant);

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

  fe::PlatformInfoManager::Instance().platform_info_map_.clear();
}

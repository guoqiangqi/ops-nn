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

/*!
 * \file weight_quant_batch_matmul_v2_transpose_fusion_pass.cc
 * \brief weight_quant_batch_matmul_v2_transpose fusion pass (pattern-based)
 */

#include "weight_quant_batch_matmul_v2_transpose_fusion_pass.h"

#include <cmath>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "ge/ge_utils.h"
#include "graph/utils/type_utils.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "es_math_ops.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
static const char *kFusedOpType = "WeightQuantBatchMatmulV2TransposeFusionPass";
static const char *kFusedOpTypeNZ = "WeightQuantBatchMatmulV2TransposeNZFusionPass";
static const char *kOpTypeTranspose = "Transpose";
static const char *kOpTypeTransposeD = "TransposeD";
static const char *kOpTypeReshape = "Reshape";
static const char *kOpTypeWeightQuantBatchMatmulV2 = "WeightQuantBatchMatmulV2";

static const char *kAntiQuantOffsetNodeSuffix = "_AntiQuantOffset";
static const char *kQuantScaleNodeSuffix = "_QuantScale";
static const char *kQuantOffsetNodeSuffix = "_QuantOffset";
static const char *kBiasNodeSuffix = "_Bias";

static const int kXIndex = 0;
static const int kWeightIndex = 1;
static const int kAntiquantScaleIndex = 2;
static const int kAntiquantOffsetIndex = 3;
static const int64_t kWeightQuantBatchMatmulV2CaptureIdx = 0;

static const int64_t MIN_NODE_NUM = 3;

bool IsTargetPlatform() {
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS) {
    OP_LOGW(kFusedOpType, "Get platform info failed");
    return false;
  }

  bool support_l0c2out = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                        platform_info.ai_core_intrinsic_dtype_map.end();
  if (!support_l0c2out) {
    OP_LOGD(kFusedOpType, "Platform does not support l0c2out");
    return false;
  }

  return true;
}

bool CheckNodeDtype(const NodeIo& x_node_io, const NodeIo& weight_node_io, const NodeIo& output_node_io) {
  TensorDesc x_desc;
  x_node_io.node.GetInputDesc(x_node_io.index, x_desc);
  DataType x_dtype = x_desc.GetDataType();

  TensorDesc weight_desc;
  weight_node_io.node.GetInputDesc(weight_node_io.index, weight_desc);
  DataType weight_dtype = weight_desc.GetDataType();

  TensorDesc output_desc;
  output_node_io.node.GetOutputDesc(output_node_io.index, output_desc);
  DataType output_dtype = output_desc.GetDataType();

  // Check x dtype: must be FLOAT16 or BF16
  if (x_dtype != DT_FLOAT16 && x_dtype != DT_BF16) {
    OP_LOGD(kFusedOpType, "Input x dtype is %s, must be FLOAT16 or BF16",
             TypeUtils::DataTypeToSerialString(x_dtype).c_str());
    return false;
  }

  // Check weight dtype: must be INT4, INT8, INT32, FLOAT, FLOAT4_E2M1, FLOAT8_E4M3FN, or HIFLOAT8
  if (weight_dtype != DT_INT4 && weight_dtype != DT_INT8 && weight_dtype != DT_INT32 &&
      weight_dtype != DT_FLOAT && weight_dtype != DT_FLOAT4_E2M1 &&
      weight_dtype != DT_FLOAT8_E4M3FN && weight_dtype != DT_HIFLOAT8) {
    OP_LOGD(kFusedOpType, "Input weight dtype is %s, must be INT4/INT8/INT32/FP32/FP4_E2M1/FP8_E4M3FN/HIFLOAT8",
             TypeUtils::DataTypeToSerialString(weight_dtype).c_str());
    return false;
  }

  // Check output dtype: must be FLOAT16, BF16, or INT8
  if (output_dtype != DT_FLOAT16 && output_dtype != DT_BF16 && output_dtype != DT_INT8) {
    OP_LOGD(kFusedOpType, "Output dtype is %s, must be FLOAT16/BF16/INT8",
             TypeUtils::DataTypeToSerialString(output_dtype).c_str());
    return false;
  }

  return true;
}

bool CheckNodeShape(const NodeIo& x_node_io, const NodeIo& weight_node_io) {
  TensorDesc x_desc;
  if (x_node_io.node.GetInputDesc(x_node_io.index, x_desc) != SUCCESS) {
    if (x_node_io.node.GetOutputDesc(x_node_io.index, x_desc) != SUCCESS) {
      OP_LOGD(kFusedOpType, "Failed to get x shape");
      return false;
    }
  }
  Shape x_shape = x_desc.GetShape();

  TensorDesc weight_desc;
  if (weight_node_io.node.GetInputDesc(weight_node_io.index, weight_desc) != SUCCESS) {
    if (weight_node_io.node.GetOutputDesc(weight_node_io.index, weight_desc) != SUCCESS) {
      OP_LOGD(kFusedOpType, "Failed to get weight shape");
      return false;
    }
  }
  Shape weight_shape = weight_desc.GetShape();

  // Check shape length: must be 2
  if (x_shape.GetDimNum() != 2 || weight_shape.GetDimNum() != 2) {
    OP_LOGD(kFusedOpType, "Input x and weight shape must be 2D, got %zu and %zu",
             x_shape.GetDimNum(), weight_shape.GetDimNum());
    return false;
  }

  return true;
}

static Status InferShape(const GraphUniqPtr& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OP_LOGD(kFusedOpType, "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

bool HasTransposeNode(const std::vector<SubgraphInput>& subgraph_inputs, int input_index) {
  auto input_nodes = subgraph_inputs[input_index].GetAllInputs();
  if (!input_nodes.empty()) {
    AscendString node_type;
    input_nodes[0].node.GetType(node_type);
    if (node_type == kOpTypeTranspose || node_type == kOpTypeTransposeD) {
      return true;
    }
  }
  return false;
}

bool SetTransposeAttribute(GNode& node, const char* attr_name, bool attr_value, bool has_transpose_node) {
  bool final_value = has_transpose_node ? !attr_value : attr_value;
  if (node.SetAttr(attr_name, final_value) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to set %s attribute", attr_name);
    return false;
  }
  return true;
}

bool ProcessAttributes(
    const std::unique_ptr<MatchResult>& match_result,
    const std::vector<SubgraphInput>& subgraph_inputs,
    GNode& weight_quant_node) {
  
  NodeIo captured_weight_quant_node;
  if (match_result->GetCapturedTensor(kWeightQuantBatchMatmulV2CaptureIdx, captured_weight_quant_node) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to get WeightQuantBatchMatmulV2 node from match_result");
    return false;
  }

  bool transpose_x = false;
  bool transpose_weight = false;
  if (captured_weight_quant_node.node.GetAttr("transpose_x", transpose_x) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to get transpose_x attribute from captured node");
    return false;
  }
  if (captured_weight_quant_node.node.GetAttr("transpose_weight", transpose_weight) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to get get transpose_weight attribute from captured node");
    return false;
  }

  bool has_transpose_x = HasTransposeNode(subgraph_inputs, kXIndex);
  bool has_transpose_weight = HasTransposeNode(subgraph_inputs, kWeightIndex);

  if (!SetTransposeAttribute(weight_quant_node, "transpose_x", transpose_x, has_transpose_x)) {
    return false;
  }
  if (!SetTransposeAttribute(weight_quant_node, "transpose_weight", transpose_weight, has_transpose_weight)) {
    return false;
  }

  int64_t antiquant_group_size = 0;
  if (captured_weight_quant_node.node.GetAttr("antiquant_group_size", antiquant_group_size) == SUCCESS) {
    if (weight_quant_node.SetAttr("antiquant_group_size", antiquant_group_size) != SUCCESS) {
      OP_LOGE(kFusedOpType, "Failed to set antiquant_group_size attribute");
      return false;
    }
  }
  return true;
}

// Helper functions for pattern creation
static PatternUniqPtr MakePatternTransposeX(bool hasAntiQuantOffset, bool hasQuantScale, bool hasQuantOffset,
                                            bool hasBias)
{
    std::string pattern_name = kFusedOpType;
    pattern_name += "_TransX";
    pattern_name = hasAntiQuantOffset ? pattern_name + "_AntiQuantOffset" : pattern_name;
    pattern_name = hasQuantScale ? pattern_name + "_QuantScale" : pattern_name;
    pattern_name = hasQuantOffset ? pattern_name + "_QuantOffset" : pattern_name;
    pattern_name = hasBias ? pattern_name + "_Bias" : pattern_name;
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());

    auto [input_x, input_w, input_s, input_o, intput_qs, input_qo, intpu_bias] = graph_builder.CreateInputs<7>();
    auto perm_shape = std::vector<int64_t>({2});
    auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x = es::Transpose(input_x, perm_tensor);
    if (!hasAntiQuantOffset) input_o = nullptr;
    if (!hasQuantOffset) input_qo = nullptr;
    if (!hasQuantScale) {
        intput_qs = nullptr;
        input_qo = nullptr;
    }
    if (!hasBias) intpu_bias = nullptr;

    auto weight_quant =
        es::WeightQuantBatchMatmulV2(transpose_x, input_w, input_s, input_o, intput_qs, input_qo, intpu_bias);

    auto graph = graph_builder.BuildAndReset({weight_quant});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*weight_quant.GetProducer(), 0});
    return std::move(pattern);
}

static PatternUniqPtr MakePatternTransposeWeight(bool hasAntiQuantOffset, bool hasQuantScale, bool hasQuantOffset,
                                                 bool hasBias)
{
    std::string pattern_name = kFusedOpType;
    pattern_name += "_OnlyTransWeight";
    pattern_name = hasAntiQuantOffset ? pattern_name + "_AntiQuantOffset" : pattern_name;
    pattern_name = hasQuantScale ? pattern_name + "_QuantScale" : pattern_name;
    pattern_name = hasQuantOffset ? pattern_name + "_QuantOffset" : pattern_name;
    pattern_name = hasBias ? pattern_name + "_Bias" : pattern_name;
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());

    auto [input_x, input_w, input_s, input_o, intput_qs, input_qo, intpu_bias] = graph_builder.CreateInputs<7>();
    auto perm_shape = std::vector<int64_t>({2});
    auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_weight = es::Transpose(input_w, perm_tensor);

    if (!hasAntiQuantOffset) input_o = nullptr;
    if (!hasQuantOffset) input_qo = nullptr;
    if (!hasQuantScale) {
      intput_qs = nullptr;
      input_qo = nullptr;
    }
    if (!hasBias) intpu_bias = nullptr;

    auto weight_quant = es::WeightQuantBatchMatmulV2(input_x, transpose_weight, input_s, input_o,
                                                     intput_qs, input_qo, intpu_bias);

    auto graph = graph_builder.BuildAndReset({weight_quant});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

    return std::move(pattern);
}

static PatternUniqPtr MakePatternTransposeXWeightScaleOffset(bool hasAntiQuantOffset, bool hasQuantScale,
                                                             bool hasQuantOffset, bool hasBias)
{
    std::string pattern_name = kFusedOpType;
    pattern_name += "_TransXWeight";
    pattern_name = hasAntiQuantOffset ? pattern_name + "_AntiQuantOffset" : pattern_name;
    pattern_name = hasQuantScale ? pattern_name + "_QuantScale" : pattern_name;
    pattern_name = hasQuantOffset ? pattern_name + "_QuantOffset" : pattern_name;
    pattern_name = hasBias ? pattern_name + "_Bias" : pattern_name;
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());

    auto [input_x, input_w, input_s, input_o, intput_qs, input_qo, intpu_bias] = graph_builder.CreateInputs<7>();
    auto perm_shape_x = std::vector<int64_t>({2});
    auto perm_shape_w = std::vector<int64_t>({2});
    auto perm_shape_s = std::vector<int64_t>({2});
    auto perm_shape_o = std::vector<int64_t>({2});
    auto perm_x = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_x, DT_INT32, FORMAT_ND);
    auto perm_tensor_weight =
        graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
    auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_s, DT_INT32, FORMAT_ND);
    auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_o, DT_INT32, FORMAT_ND);
    auto transpose_x = es::Transpose(input_x, perm_x);
    auto transpose_weight = es::Transpose(input_w, perm_tensor_weight);
    auto transpose_scale = es::Transpose(input_s, perm_tensor_s);
    auto transpose_offset = es::Transpose(input_o, perm_tensor_o);

    if (!hasAntiQuantOffset) transpose_offset = nullptr;
    if (!hasQuantOffset) input_qo = nullptr;
    if (!hasQuantScale) {
      intput_qs = nullptr;
      input_qo = nullptr;
    }
    if (!hasBias) intpu_bias = nullptr;

    auto weight_quant = es::WeightQuantBatchMatmulV2(transpose_x, transpose_weight, transpose_scale, transpose_offset,
                                                     intput_qs, input_qo, intpu_bias);

    auto graph = graph_builder.BuildAndReset({weight_quant});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

    return std::move(pattern);
}

static PatternUniqPtr MakePatternTransposeScaleOffset(bool hasAntiQuantOffset, bool hasQuantScale, bool hasQuantOffset,
                                                      bool hasBias)
{
    std::string pattern_name = kFusedOpType;
    pattern_name += "_TransWeightScale";
    pattern_name = hasAntiQuantOffset ? pattern_name + "_AntiQuantOffset" : pattern_name;
    pattern_name = hasQuantScale ? pattern_name + "_QuantScale" : pattern_name;
    pattern_name = hasQuantOffset ? pattern_name + "_QuantOffset" : pattern_name;
    pattern_name = hasBias ? pattern_name + "_Bias" : pattern_name;
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());

    auto [input_x, input_w, input_s, input_o, intput_qs, input_qo, intpu_bias] = graph_builder.CreateInputs<7>();
    auto perm_shape_w = std::vector<int64_t>({2});
    auto perm_shape_s = std::vector<int64_t>({2});
    auto perm_shape_o = std::vector<int64_t>({2});
    auto perm_tensor_weight =
        graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
    auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_s, DT_INT32, FORMAT_ND);
    auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_o, DT_INT32, FORMAT_ND);
    auto transpose_weight = es::Transpose(input_w, perm_tensor_weight);
    auto transpose_scale = es::Transpose(input_s, perm_tensor_s);
    auto transpose_offset = es::Transpose(input_o, perm_tensor_o);

    if (!hasAntiQuantOffset) transpose_offset = nullptr;
    if (!hasQuantOffset) input_qo = nullptr;
    if (!hasQuantScale) {
      intput_qs = nullptr;
      input_qo = nullptr;
    }
    if (!hasBias) intpu_bias = nullptr;

    auto weight_quant = es::WeightQuantBatchMatmulV2(input_x, transpose_weight, transpose_scale, transpose_offset,
                                                     intput_qs, input_qo, intpu_bias);

    auto graph = graph_builder.BuildAndReset({weight_quant});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

    return std::move(pattern);
}

static PatternUniqPtr MakePatternReshapeScaleOffset(bool hasAntiQuantOffset, bool hasQuantScale, bool hasQuantOffset,
                                                    bool hasBias)
{
    std::string pattern_name = kFusedOpType;
    pattern_name += "_reshape";
    pattern_name = hasAntiQuantOffset ? pattern_name + "_AntiQuantOffset" : pattern_name;
    pattern_name = hasQuantScale ? pattern_name + "_QuantScale" : pattern_name;
    pattern_name = hasQuantOffset ? pattern_name + "_QuantOffset" : pattern_name;
    pattern_name = hasBias ? pattern_name + "_Bias" : pattern_name;
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());
    auto [input_x, input_w, input_s, input_o, intput_qs, input_qo, intpu_bias] = graph_builder.CreateInputs<7>();

    // 使用 CreateConst 创建 shape 常量（使用通配符形状 {-1, -1}）
    auto reshape_shape_scale = std::vector<int64_t>({-1, -1});
    auto reshape_shape_offset = std::vector<int64_t>({-1, -1});
    auto reshape_tensor_scale =
        graph_builder.CreateConst(std::vector<int32_t>({-1, -1}), reshape_shape_scale, DT_INT32, FORMAT_ND);
    auto reshape_tensor_offset =
        graph_builder.CreateConst(std::vector<int32_t>({-1, -1}), reshape_shape_offset, DT_INT32, FORMAT_ND);

    auto perm_shape_w = std::vector<int64_t>({2});
    auto perm_tensor_weight =
        graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape_w, DT_INT32, FORMAT_ND);
    auto transpose_weight = es::Transpose(input_w, perm_tensor_weight);

    auto reshape_scale = es::Reshape(input_s, reshape_tensor_scale);
    auto reshape_offset = es::Reshape(input_o, reshape_tensor_offset);

    if (!hasAntiQuantOffset) reshape_offset = nullptr;
    if (!hasQuantOffset) input_qo = nullptr;
    if (!hasQuantScale) {
      intput_qs = nullptr;
      input_qo = nullptr;
    }
    if (!hasBias) intpu_bias = nullptr;

    auto weight_quant = es::WeightQuantBatchMatmulV2(input_x, transpose_weight, reshape_scale, reshape_offset,
                                                     intput_qs, input_qo, intpu_bias);

    auto graph = graph_builder.BuildAndReset({weight_quant});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

    return std::move(pattern);
}

} // namespace

std::vector<PatternUniqPtr> WeightQuantBatchMatmulV2TransposeFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    // 传入所有情况的bool值：2的4次方=16
    for (int i = 0; i < 16; ++i) {
        // Pattern 1: Transpose(x) + Transpose(weight) + Transpose(scale) + Transpose(offset) ->
        // WeightQuantBatchMatmulV2
        patterns.emplace_back(
            MakePatternTransposeXWeightScaleOffset((i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0));
        // Pattern 2: Transpose(weight) + Transpose(scale) + Transpose(offset) -> WeightQuantBatchMatmulV2
        patterns.emplace_back(MakePatternTransposeScaleOffset((i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0));
        // Pattern 3: Transpose(weight) + Reshape(scale) + Reshape(offset) -> WeightQuantBatchMatmulV2
        patterns.emplace_back(MakePatternReshapeScaleOffset((i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0));
        // Pattern 4: Transpose(x) -> WeightQuantBatchMatmulV2
        patterns.emplace_back(MakePatternTransposeX((i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0));
        // Pattern 5: Transpose(weight) -> WeightQuantBatchMatmulV2
        patterns.emplace_back(MakePatternTransposeWeight((i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0));
    }

    return patterns;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::MeetRequirements(
    const std::unique_ptr<MatchResult>& match_result) {
  OP_LOGD(kFusedOpType, "Enter MeetRequirements for WeightQuantBatchMatmulV2TransposeFusionPass");

  // Check platform
  if (!IsTargetPlatform()) {
    OP_LOGD(kFusedOpType, "Platform check failed");
    return false;
  }

  // Get subgraph inputs
  std::vector<SubgraphInput> subgraph_inputs;
  match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

  if (subgraph_inputs.size() < MIN_NODE_NUM) {
    OP_LOGD(kFusedOpType, "Invalid number of inputs: %zu", subgraph_inputs.size());
    return false;
  }

  // Get subgraph outputs
  std::vector<SubgraphOutput> subgraph_outputs;
  match_result->ToSubgraphBoundary()->GetAllOutputs(subgraph_outputs);

  if (subgraph_outputs.empty()) {
    OP_LOGD(kFusedOpType, "No outputs found");
    return false;
  }

  // Check data types - get NodeIo from SubgraphInput
  auto x_input_node = subgraph_inputs[kXIndex].GetAllInputs().at(0);
  auto weight_input_node = subgraph_inputs[kWeightIndex].GetAllInputs().at(0);
  NodeIo output_node;
  if (subgraph_outputs[0].GetOutput(output_node) != SUCCESS) {
    OP_LOGD(kFusedOpType, "Failed to get output node");
    return false;
  }

  if (!CheckNodeDtype(x_input_node, weight_input_node, output_node)) {
    OP_LOGD(kFusedOpType, "Data type check failed");
    return false;
  }

  // Check shapes
  if (!CheckNodeShape(x_input_node, weight_input_node)) {
    OP_LOGD(kFusedOpType, "Shape check failed");
    return false;
  }

  return true;
}

std::unique_ptr<Graph> WeightQuantBatchMatmulV2TransposeFusionPass::Replacement(
    const std::unique_ptr<MatchResult>& match_result) {
  OP_LOGD(kFusedOpType, "Enter Replacement for WeightQuantBatchMatmulV2TransposeFusionPass");

  // Get subgraph inputs
  std::vector<SubgraphInput> subgraph_inputs;
  match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

  // Extract input information
  std::vector<Shape> input_shapes;
  std::vector<DataType> input_dtypes;
  std::vector<Format> input_formats;

  for (const auto& subgraph_input : subgraph_inputs) {
    auto match_node = subgraph_input.GetAllInputs().at(0);
    TensorDesc desc;
    match_node.node.GetInputDesc(match_node.index, desc);
    input_shapes.push_back(desc.GetShape());
    input_dtypes.push_back(desc.GetDataType());
    input_formats.push_back(desc.GetFormat());
  }

  // Build replacement graph
  auto replace_builder = es::EsGraphBuilder("replacement");

  auto r_input_x = replace_builder.CreateInput(
      kXIndex, "x", input_dtypes[kXIndex], input_formats[kXIndex], input_shapes[kXIndex].GetDims());
  auto r_input_weight = replace_builder.CreateInput(
      kWeightIndex, "weight", input_dtypes[kWeightIndex], input_formats[kWeightIndex],
      input_shapes[kWeightIndex].GetDims());
  auto r_input_scale = replace_builder.CreateInput(
      kAntiquantScaleIndex, "antiquant_scale", input_dtypes[kAntiquantScaleIndex], input_formats[kAntiquantScaleIndex],
      input_shapes[kAntiquantScaleIndex].GetDims());

  AscendString pattern_name;
  match_result->GetPatternGraph().GetName(pattern_name);
  std::string pattern_name_str = pattern_name.GetString();

  int i = MIN_NODE_NUM;
  es::EsTensorHolder r_input_offset = nullptr;
  es::EsTensorHolder r_input_quant_scale = nullptr;
  es::EsTensorHolder r_input_quant_offset = nullptr;
  es::EsTensorHolder r_input_bias = nullptr;

  if (pattern_name_str.find(kAntiQuantOffsetNodeSuffix) != std::string::npos) {
      r_input_offset = replace_builder.CreateInput(i, "antiquant_offset", input_dtypes[i], input_formats[i],
                                                        input_shapes[i].GetDims());
      i++;
  }
  if (pattern_name_str.find(kQuantScaleNodeSuffix) != std::string::npos) {
      r_input_quant_scale = replace_builder.CreateInput(i, "quant_scale", input_dtypes[i], input_formats[i],
                                                        input_shapes[i].GetDims());
      i++;
  }
  if (pattern_name_str.find(kQuantOffsetNodeSuffix) != std::string::npos) {
      r_input_quant_offset = replace_builder.CreateInput(i, "quant_offset", input_dtypes[i], input_formats[i],
                                                        input_shapes[i].GetDims());
      i++;
  }
  if (pattern_name_str.find(kBiasNodeSuffix) != std::string::npos) {
      r_input_bias = replace_builder.CreateInput(i, "bias", input_dtypes[i], input_formats[i],
                                                        input_shapes[i].GetDims());
      i++;
  }

  es::EsTensorHolder weight_quant = es::WeightQuantBatchMatmulV2(r_input_x, r_input_weight, r_input_scale, r_input_offset, r_input_quant_scale, r_input_quant_offset, r_input_bias);


  // 获取替换图的节点
  GNode weight_quant_node = *weight_quant.GetProducer();

  // 处理转置属性
  if (!ProcessAttributes(match_result, subgraph_inputs, weight_quant_node)) {
    OP_LOGE(kFusedOpType, "process attributes failed");
    return nullptr;
  }

  // Build replacement graph
  auto replace_graph = replace_builder.BuildAndReset({weight_quant});

  // Infer shape
  if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
    OP_LOGE(kFusedOpType, "InferShape for replacement failed");
    return nullptr;
  }

  return std::move(replace_graph);
}

// Register the fusion pass
REG_FUSION_PASS(WeightQuantBatchMatmulV2TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);

bool WeightQuantBatchMatmulV2TransposeNZFusionPass::MeetRequirements(
    const std::unique_ptr<MatchResult>& match_result) {
  OP_LOGD(kFusedOpTypeNZ, "Enter MeetRequirements for WeightQuantBatchMatmulV2TransposeNZFusionPass");

  // Check platform info
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS) {
    OP_LOGW(kFusedOpTypeNZ, "Get platform info failed");
    return false;
  }

  bool support_l0c2out = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_ub2out") !=
                    platform_info.ai_core_intrinsic_dtype_map.end();
  if (!support_l0c2out) {
    OP_LOGD(kFusedOpTypeNZ, "Platform does not support l0c2out");
    return false;
  }

  // Call parent class MeetRequirements
  return WeightQuantBatchMatmulV2TransposeFusionPass::MeetRequirements(match_result);
}

// Register the NZ fusion pass
REG_FUSION_PASS(WeightQuantBatchMatmulV2TransposeNZFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops

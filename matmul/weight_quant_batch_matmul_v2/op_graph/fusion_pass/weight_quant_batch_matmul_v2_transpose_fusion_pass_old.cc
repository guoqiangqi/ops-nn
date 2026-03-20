/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023 All rights reserved.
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
 * \brief weight_quant_batch_matmul_v2_transpose_fusion_pass
 *
 */

#include "weight_quant_batch_matmul_v2_transpose_fusion_pass.h"

#include <cmath>
#include <string>
#include <vector>

#include "anchor_util.h"
#include "error_util.h"
#include "fp16_t.hpp"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph_optimizer/fusion_common/fusion_turbo.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "op_log.h"
#include "pattern_fusion_util.h"
#include "platform/platform_info.h"

namespace fe {
namespace {
static const char *kFusedOpType = "WeightQuantBatchMatmulV2transposeFusionPass";
static const char *kFusedOpTypeNZ = "WeightQuantBatchMatmulV2transposeNZFusionPass";
// optype of node in weight_quant_batchmatmul_transpose
static const char *kOpTypeTranspose = "Transpose";
static const char *kOpTypeTransposeD = "TransposeD";
static const char *kOpTypeReshape = "Reshape";
static const char *kOpTypeWeightQuantBatchMatmulV2= "WeightQuantBatchMatmulV2";
// name in weight_quant_batchmatmul_transpose
static const char *kNameTranspose = "transpose";
static const char *kNameWeightQuantBatchMatmulV2 = "weight_quant_batch_matmul_v2";

static const int kMatMulLength = 2;
static const int kXIndex = 0;
static const int kWeightIndex = 1;
static const int kAntiquantScaleIndex = 2;
static const int kAntiquantOffsetIndex = 3;

bool UpdateInputDesc(const string& name, ge::NodePtr fromNode, ge::NodePtr toNode) {
  FUSION_PASS_CHECK(
    fromNode->GetOpDesc() == nullptr,
    OP_LOGW(kFusedOpType, "get the desc of input [%s] failed", name.c_str()), return false);
  FUSION_PASS_CHECK(
    toNode->GetOpDesc()->UpdateInputDesc(name, fromNode->GetOpDesc()->GetInputDesc(0)) != GRAPH_SUCCESS,
    OP_LOGW(kFusedOpType, "update the desc of input [%s] failed", name.c_str()), return false);
  return true;
}
} // namespace

vector<FusionPattern *> WeightQuantBatchMatmulV2TransposeFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;

  FusionPattern *pattern0 = new (std::nothrow) FusionPattern("WeightQuantBatchMatmulV2Transpose");
  FUSION_PASS_CHECK(pattern0 == nullptr, OP_LOGW(kFusedOpType, "Failed to new a pattern object."), return patterns);
  pattern0->AddOpDesc(kNameTranspose, {kOpTypeTranspose, kOpTypeTransposeD})
      .AddOpDesc(kNameWeightQuantBatchMatmulV2, {kOpTypeWeightQuantBatchMatmulV2})
      .SetInputs(kNameWeightQuantBatchMatmulV2, {kNameTranspose})
      .SetOutput(kNameWeightQuantBatchMatmulV2);
  patterns.push_back(pattern0);

  return patterns;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckPlatForm() {
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS) {
    OP_LOGW(kFusedOpType, "Fail to get platform info");
    return false;
  }
  bool support_l0c2out = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                         platform_info.ai_core_intrinsic_dtype_map.end();
  FUSION_PASS_CHECK(!support_l0c2out, OP_LOGW(kFusedOpType, "The pattern need support l0c2out"),
                    return false);
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::UpdateDesc() {
  if (node_transpose_x != nullptr) {
    if (!UpdateInputDesc("x", node_transpose_x, node_weight_quant_batch_matmul_v2)) {
      return false;
    }
  }
  if (node_transpose_weight != nullptr) {
    if (!UpdateInputDesc("weight", node_transpose_weight, node_weight_quant_batch_matmul_v2)) {
      return false;
    }
  }
  if (node_transpose_scale != nullptr) {
    if (!UpdateInputDesc("antiquant_scale", node_transpose_scale, node_weight_quant_batch_matmul_v2)) {
      return false;
    }
  }
  if (node_transpose_offset != nullptr) {
    if (!UpdateInputDesc("antiquant_offset", node_transpose_offset, node_weight_quant_batch_matmul_v2)) {
      return false;
    }
  }
  if (node_reshape_scale != nullptr) {
    if (!UpdateInputDesc("antiquant_scale", node_reshape_scale, node_weight_quant_batch_matmul_v2)) {
      return false;
    }
  }
  if (node_reshape_offset != nullptr) {
    if (!UpdateInputDesc("antiquant_offset", node_reshape_offset, node_weight_quant_batch_matmul_v2)) {
      return false;
    }
  }
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::RemoveNode(ge::ComputeGraph &graph) {
  if (node_transpose_x != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(node_transpose_x) != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove the transpose x."),
                      return false);
  }
  if (node_transpose_weight != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(node_transpose_weight) != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove the transpose weight."),
                      return false);
  }
  if (node_transpose_scale != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(node_transpose_scale) != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove the transpose scale."),
                      return false);
  }
  if (node_transpose_offset != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(node_transpose_offset) != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove the transpose offset."),
                      return false);
  }
  if (node_reshape_scale != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(node_reshape_scale) != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove the reshape scale."),
                      return false);
  }
  if (node_reshape_offset != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(node_reshape_offset) != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove the reshape offset."),
                      return false);
  }
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::RelinkGraphScaleOffset() {
  if (node_transpose_scale != nullptr) {
    FUSION_PASS_CHECK(GraphUtils::RemoveEdge(node_transpose_scale->GetOutAnchor(0),
                                             node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantScaleIndex))
                                             != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove edge between transpose_scale and weight_quant_bmm_v2"),
                      return false);
    FUSION_PASS_CHECK(GraphUtils::AddEdge(node_input_scale->GetOutAnchor(0),
                                          node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantScaleIndex))
                                          != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to add edge between input_scale and weight_quant_bmm_v2"),
                      return false);
  }
  if (node_transpose_offset != nullptr) {
    FUSION_PASS_CHECK(GraphUtils::RemoveEdge(node_transpose_offset->GetOutAnchor(0),
                                             node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantOffsetIndex))
                                             != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove edge between transpose_offset and weight_quant_bmm_v2"),
                      return false);
    FUSION_PASS_CHECK(GraphUtils::AddEdge(node_input_offset->GetOutAnchor(0),
                                          node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantOffsetIndex))
                                          != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to add edge between input_offset and weight_quant_bmm_v2"),
                      return false);
  }
  if (node_reshape_scale != nullptr) {
    FUSION_PASS_CHECK(GraphUtils::RemoveEdge(node_reshape_scale->GetOutAnchor(0),
                                             node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantScaleIndex))
                                             != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove edge between reshape_scale and weight_quant_bmm_v2"),
                      return false);
    FUSION_PASS_CHECK(GraphUtils::AddEdge(node_input_scale->GetOutAnchor(0),
                                          node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantScaleIndex))
                                          != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to add edge between input_scale and weight_quant_bmm_v2"),
                      return false);
  }
  if (node_reshape_offset != nullptr) {
    FUSION_PASS_CHECK(GraphUtils::RemoveEdge(node_reshape_offset->GetOutAnchor(0),
                                             node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantOffsetIndex))
                                             != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to remove edge between reshape_offset and weight_quant_bmm_v2"),
                      return false);
    FUSION_PASS_CHECK(GraphUtils::AddEdge(node_input_offset->GetOutAnchor(0),
                                          node_weight_quant_batch_matmul_v2->GetInDataAnchor(kAntiquantOffsetIndex))
                                          != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to add edge between input_offset and weight_quant_bmm_v2"),
                      return false);
  }
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::RelinkGraph() {
  if (node_transpose_x != nullptr) {
    FUSION_PASS_CHECK(
      GraphUtils::RemoveEdge(node_transpose_x->GetOutAnchor(0),
                             node_weight_quant_batch_matmul_v2->GetInDataAnchor(kXIndex)) != GRAPH_SUCCESS,
      OP_LOGW(kFusedOpType, "failed to remove edge between transpose_x and weight_quant_bmm_v2"), return false);
    FUSION_PASS_CHECK(GraphUtils::AddEdge(node_input_x->GetOutAnchor(0),
                                          node_weight_quant_batch_matmul_v2->GetInDataAnchor(kXIndex)) != GRAPH_SUCCESS,
                      OP_LOGW(kFusedOpType, "failed to add edge between input_x and weight_quant_bmm_v2"),
                      return false);
  }
  if (node_transpose_weight != nullptr) {
    FUSION_PASS_CHECK(
      GraphUtils::RemoveEdge(node_transpose_weight->GetOutAnchor(0),
                             node_weight_quant_batch_matmul_v2->GetInDataAnchor(kWeightIndex)) != GRAPH_SUCCESS,
      OP_LOGW(kFusedOpType, "failed to remove edge between transpose_weight and weight_quant_bmm_v2"), return false);
    FUSION_PASS_CHECK(
      GraphUtils::AddEdge(node_input_weight->GetOutAnchor(0),
                          node_weight_quant_batch_matmul_v2->GetInDataAnchor(kWeightIndex)) != GRAPH_SUCCESS,
      OP_LOGW(kFusedOpType, "failed to add edge between input_weight and weight_quant_bmm_v2"), return false);
  }
  FUSION_PASS_CHECK(RelinkGraphScaleOffset() == false,
                    OP_LOGW(kFusedOpType, "failed to relink edge between scale/offset and weight_quant_bmm_v2"),
                    return false);
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckAntiQuantTranspose() {
  ge::NodePtr node_scale = FusionTurbo::GetPeerOutNode(node_weight_quant_batch_matmul_v2, kAntiquantScaleIndex);

  ge::NodePtr node_offset = nullptr;
  if (GetPeerOutAnchorWithInDataAnchor(node_weight_quant_batch_matmul_v2, kAntiquantOffsetIndex) != nullptr) {
    node_offset = FusionTurbo::GetPeerOutNode(node_weight_quant_batch_matmul_v2, kAntiquantOffsetIndex);
  }

  FUSION_PASS_CHECK(node_scale == nullptr,
                    OP_LOGW(kFusedOpType, "the input node scale of node_weight_quant_batch_matmul_v2 is null"),
                           return false);
  if (node_scale->GetType() == kOpTypeTranspose || node_scale->GetType() == kOpTypeTransposeD) {
    node_transpose_scale = node_scale;
    node_input_scale = FusionTurbo::GetPeerOutNode(node_transpose_scale, 0);
    FUSION_PASS_CHECK(node_input_scale == nullptr,
                      OP_LOGW(kFusedOpType, "the input node of transpose scale is null"), return false);
  }
  if (node_offset != nullptr &&
      (node_offset->GetType() == kOpTypeTranspose || node_offset->GetType() == kOpTypeTransposeD)) {
    node_transpose_offset = node_offset;
    node_input_offset = FusionTurbo::GetPeerOutNode(node_transpose_offset, 0);
    FUSION_PASS_CHECK(node_input_offset == nullptr,
                      OP_LOGW(kFusedOpType, "the input node of transpose offset is null"), return false);
  }
  return true;
}

static bool CheckReshapeTranspose(const vector<int64_t> &input_shape, const vector<int64_t> &output_shape) {
  if (input_shape.size() == 1 && output_shape.size() == 1) {
    return true;
  }
  if (input_shape.size() != kMatMulLength && output_shape.size() != kMatMulLength) {
    return false;
  }
  // 当反量化参数Reshape后传入算子，Reshape节点输入shape为2维且其中含有1
  // 则Reshape和Transpose操作等价，按原有图融合逻辑消除Reshape节点
  if (input_shape[0] == 1 || input_shape[1] == 1) {
    return true;
  }
  return false;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckTranspose() {
  ge::NodePtr node_x = FusionTurbo::GetPeerOutNode(node_weight_quant_batch_matmul_v2, kXIndex);
  ge::NodePtr node_weight = FusionTurbo::GetPeerOutNode(node_weight_quant_batch_matmul_v2, kWeightIndex);
  FUSION_PASS_CHECK(node_x == nullptr,
                    OP_LOGW(kFusedOpType, "the input node x of node_weight_quant_batch_matmul_v2 is null"),
                    return false);
  FUSION_PASS_CHECK(node_weight == nullptr,
                    OP_LOGW(kFusedOpType, "the input node weight of node_weight_quant_batch_matmul_v2 is null"),
                    return false);
  if (node_x->GetType() == kOpTypeTranspose || node_x->GetType() == kOpTypeTransposeD) {
    node_transpose_x = node_x;
    node_input_x = FusionTurbo::GetPeerOutNode(node_transpose_x, 0);
    FUSION_PASS_CHECK(node_input_x == nullptr,
                      OP_LOGW(kFusedOpType, "the input node of transpose x is null"), return false);
  }
  if (node_weight->GetType() == kOpTypeTranspose || node_weight->GetType() == kOpTypeTransposeD) {
    node_transpose_weight = node_weight;
    node_input_weight = FusionTurbo::GetPeerOutNode(node_transpose_weight, 0);
    FUSION_PASS_CHECK(node_input_weight == nullptr,
                      OP_LOGW(kFusedOpType, "the input node of transpose weight is null"), return false);
  }
  FUSION_PASS_CHECK(node_transpose_x == nullptr && node_transpose_weight == nullptr,
                    OP_LOGW(kFusedOpType, "there is not transpose before input x and weight"),
                    return false);
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckAntiQuantReshape(
  ge::GeTensorDescPtr& intput_antiquant_scale_desc) {
  auto node_scale = FusionTurbo::GetPeerOutNode(node_weight_quant_batch_matmul_v2, kAntiquantScaleIndex);
  FUSION_PASS_CHECK(node_scale == nullptr,
                    OP_LOGW(kFusedOpType, "the input node antiqunatscale of node_weight_quant_batch_matmul_v2 is null"),
                    return false);
  if (node_scale->GetType() == kOpTypeReshape) {
    node_reshape_scale = node_scale;
    node_input_scale = FusionTurbo::GetPeerOutNode(node_reshape_scale, 0);
    FUSION_PASS_CHECK(node_input_scale == nullptr,
                      OP_LOGW(kFusedOpType, "the input node of reshape antiquantscale is null"), return false);
    auto reshape_scale_intput_desc = GetCurrNodeMutableInputDesc(node_input_scale, 0);
    FUSION_PASS_CHECK(reshape_scale_intput_desc == nullptr,
                      CUBE_INNER_ERR_REPORT(kFusedOpType, "reshape_scale_intput_desc is null."), return false);
    FUSION_PASS_CHECK(!CheckReshapeTranspose(reshape_scale_intput_desc->GetShape().GetDims(),
                                             intput_antiquant_scale_desc->GetShape().GetDims()),
                      OP_LOGW(kFusedOpType, "the input and output shape of reshape_scale is not transposed"),
                      return false);
  }
  auto node_offset = FusionTurbo::GetPeerOutNode(node_weight_quant_batch_matmul_v2, kAntiquantOffsetIndex);
  if (node_offset != nullptr && node_offset->GetType() == kOpTypeReshape) {
    node_reshape_offset = node_offset;
    node_input_offset = FusionTurbo::GetPeerOutNode(node_reshape_offset, 0);
    FUSION_PASS_CHECK(node_input_offset == nullptr,
                      OP_LOGW(kFusedOpType, "the input node of reshape antiquantoffset is null"), return false);

    auto reshape_offset_intput_desc = GetCurrNodeMutableInputDesc(node_input_offset, 0);
    FUSION_PASS_CHECK(reshape_offset_intput_desc == nullptr,
                      CUBE_INNER_ERR_REPORT(kFusedOpType, "reshape_offset_intput_desc is null."), return false);
    auto reshape_offset_output_desc =
      GetCurrNodeMutableInputDesc(node_weight_quant_batch_matmul_v2, kAntiquantOffsetIndex);
    FUSION_PASS_CHECK(reshape_offset_output_desc == nullptr,
                      CUBE_INNER_ERR_REPORT(kFusedOpType, "reshape_offset_output_desc is null."), return false);
    FUSION_PASS_CHECK(!CheckReshapeTranspose(reshape_offset_intput_desc->GetShape().GetDims(),
                                             reshape_offset_output_desc->GetShape().GetDims()),
                      OP_LOGW(kFusedOpType, "the input and output shape of reshape_offset is not transposed"),
                      return false);
  }
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckNodeShape(ge::GeTensorDescPtr &input_x_desc,
                                                                 ge::GeTensorDescPtr &input_weight_desc) {
  auto input_x_shape = input_x_desc->GetOriginShape().GetDims();
  auto input_weight_shape = input_weight_desc->GetOriginShape().GetDims();
  FUSION_PASS_CHECK(input_x_shape.size() != kMatMulLength || input_weight_shape.size() != kMatMulLength,
                    OP_LOGW(kFusedOpType, "input x and weight shape length is %zu and %zu, which is not 2",
                            input_x_shape.size(), input_weight_shape.size()),
                    return false);
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckNodeDtype(ge::GeTensorDescPtr &input_x_desc,
                                                                 ge::GeTensorDescPtr &input_weight_desc,
                                                                 ge::GeTensorDescPtr &output_desc) {
  FUSION_PASS_CHECK(input_x_desc->GetDataType() != ge::DT_FLOAT16 && input_x_desc->GetDataType() != ge::DT_BF16,
                    OP_LOGW(kFusedOpType, "input x dtype is %s, which must be float16 or bfloat16",
                            ge::TypeUtils::DataTypeToAscendString(input_x_desc->GetDataType()).GetString()),
                    return false);
  FUSION_PASS_CHECK(
      input_weight_desc->GetDataType() != ge::DT_INT4 && input_weight_desc->GetDataType() != ge::DT_INT8 &&
          input_weight_desc->GetDataType() != ge::DT_INT32 && input_weight_desc->GetDataType() != ge::DT_FLOAT &&
          input_weight_desc->GetDataType() != ge::DT_FLOAT4_E2M1 &&
          input_weight_desc->GetDataType() != ge::DT_FLOAT8_E4M3FN &&
          input_weight_desc->GetDataType() != ge::DT_HIFLOAT8,
      OP_LOGW(
          kFusedOpType,
          "input weight dtype is %s, which must be int4, int8, int32, fp32, fp4_e2m1, fp8_e4m3fn or hifp8",
          ge::TypeUtils::DataTypeToAscendString(input_weight_desc->GetDataType()).GetString()),
      return false);
  FUSION_PASS_CHECK(output_desc->GetDataType() != ge::DT_FLOAT16 && output_desc->GetDataType() != ge::DT_BF16 &&
                    output_desc->GetDataType() != ge::DT_INT8,
                    OP_LOGW(kFusedOpType, "output dtype is %s, which must be float16 or bfloat16 or int8",
                            ge::TypeUtils::DataTypeToAscendString(input_weight_desc->GetDataType()).GetString()),
                    return false);
  return true;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckNode(Mapping &mapping) {
  node_transpose = GetNodeFromMapping(kNameTranspose, mapping);
  node_weight_quant_batch_matmul_v2 = GetNodeFromMapping(kNameWeightQuantBatchMatmulV2, mapping);

  FUSION_PASS_CHECK(node_transpose == nullptr, OP_LOGW(kFusedOpType, "node transpose can not be null."),
                    return false);
  FUSION_PASS_CHECK(node_weight_quant_batch_matmul_v2 == nullptr,
                    OP_LOGW(kFusedOpType, "node node_weight_quant_batch_matmul_v2 can not be null."),
                    return false);
  FUSION_PASS_CHECK(node_weight_quant_batch_matmul_v2->GetOpDesc() == nullptr,
                    OP_LOGW(kFusedOpType, "get weight_quant_batch_matmul_v2 op desc failed"),
                    return false);
  ge::GeTensorDescPtr input_x_desc = node_weight_quant_batch_matmul_v2->GetOpDesc()->MutableInputDesc(kXIndex);
  FUSION_PASS_CHECK(input_x_desc == nullptr, OP_LOGW(kFusedOpType, "input desc of x can not be null"),
                    return false);
  ge::GeTensorDescPtr input_weight_desc =
    node_weight_quant_batch_matmul_v2->GetOpDesc()->MutableInputDesc(kWeightIndex);
  FUSION_PASS_CHECK(input_weight_desc == nullptr, OP_LOGW(kFusedOpType, "input desc of weight can not be null"),
                    return false);
  ge::GeTensorDescPtr output_desc = node_weight_quant_batch_matmul_v2->GetOpDesc()->MutableOutputDesc(0);
  FUSION_PASS_CHECK(output_desc == nullptr, OP_LOGW(kFusedOpType, "output desc can not be null"),
                    return false);
  ge::GeTensorDescPtr intput_antiquant_scale_desc =
    node_weight_quant_batch_matmul_v2->GetOpDesc()->MutableInputDesc(kAntiquantScaleIndex);
  FUSION_PASS_CHECK(intput_antiquant_scale_desc == nullptr,
                    OP_LOGW(kFusedOpType, "intput desc of antiquant scale can not be null"), return false);

  FUSION_PASS_CHECK(!CheckNodeDtype(input_x_desc, input_weight_desc, output_desc),
                    OP_LOGW(kFusedOpType, "input or output dtype can not support fusion"),
                    return false);
  FUSION_PASS_CHECK(!CheckNodeShape(input_x_desc, input_weight_desc),
                    OP_LOGW(kFusedOpType, "input or output shape can not support fusion"),
                    return false);
  FUSION_PASS_CHECK(!CheckTranspose(),
                    OP_LOGW(kFusedOpType, "there is not transpose meet to fusion pass"),
                    return false);
  if (node_transpose_weight != nullptr) {
    FUSION_PASS_CHECK(!CheckAntiQuantTranspose() || !CheckAntiQuantReshape(intput_antiquant_scale_desc),
                      OP_LOGW(kFusedOpType, "The input node of anti_quant is invalid"),
                      return false);
  }
  return true;
}

Status WeightQuantBatchMatmulV2TransposeFusionPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                                           vector<ge::NodePtr> &/* fusion_nodes */) {
  OP_LOGD(kFusedOpType, "The nodes is match to the pattern, begin fusing");
  FUSION_PASS_CHECK(!CheckPlatForm(), OP_LOGW(kFusedOpType, "Check platform failed"),
                    return NOT_CHANGED);
  FUSION_PASS_CHECK(!CheckNode(mapping), OP_LOGW(kFusedOpType, "the node can not support fusion"),
                    return NOT_CHANGED);
  // transpose the attr when with the transpose nodes
  if (node_transpose_x != nullptr) {
    bool trans_x;
    FUSION_PASS_CHECK(!ge::AttrUtils::GetBool(node_weight_quant_batch_matmul_v2->GetOpDesc(), "transpose_x", trans_x),
                      OP_LOGW(kFusedOpType, "get the attr transpose x failed"),
                      return NOT_CHANGED);
    FUSION_PASS_CHECK(!ge::AttrUtils::SetBool(node_weight_quant_batch_matmul_v2->GetOpDesc(), "transpose_x", !trans_x),
                      OP_LOGW(kFusedOpType, "Set the attr transpose x failed"),
                      return NOT_CHANGED);
  }
  if (node_transpose_weight != nullptr) {
    bool trans_weight;
    FUSION_PASS_CHECK(!ge::AttrUtils::GetBool(node_weight_quant_batch_matmul_v2->GetOpDesc(),
                                              "transpose_weight", trans_weight),
                      OP_LOGW(kFusedOpType, "get the attr transpose weight failed"),
                      return NOT_CHANGED);
    FUSION_PASS_CHECK(!ge::AttrUtils::SetBool(node_weight_quant_batch_matmul_v2->GetOpDesc(),
                                              "transpose_weight", !trans_weight),
                      OP_LOGW(kFusedOpType, "set the attr transpose weight failed"),
                      return NOT_CHANGED);
  }
  FUSION_PASS_CHECK(!UpdateDesc(),
                    OP_LOGE(kFusedOpType, "failed to update the input desc of node_weight_quant_batch_matmul_v2"),
                    return GRAPH_FAILED);
  FUSION_PASS_CHECK(!RelinkGraph(),
                    OP_LOGE(kFusedOpType, "failed to relink the input nodes with node_weight_quant_batch_matmul_v2"),
                    return GRAPH_FAILED);
  FUSION_PASS_CHECK(!RemoveNode(graph), OP_LOGE(kFusedOpType, "failed to remove transpose node"),
                    return GRAPH_FAILED);
  OP_LOGD(kFusedOpType, "The nodes is match to the pattern, fuse succ");
  return SUCCESS;
}

REG_PASS("WeightQuantBatchMatmulV2TransposeFusionPass", BUILT_IN_GRAPH_PASS,
         WeightQuantBatchMatmulV2TransposeFusionPass, SINGLE_SCENE_OPEN);

bool WeightQuantBatchMatmulV2TransposeNZFusionPass::CheckPlatForm() {
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS) {
    OP_LOGW(kFusedOpTypeNZ, "Fail to get platform info");
    return false;
  }
  bool support_l0c2out = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                         platform_info.ai_core_intrinsic_dtype_map.end();
  FUSION_PASS_CHECK(support_l0c2out, OP_LOGW(kFusedOpTypeNZ, "The pattern need not support l0c2out"),
                    return false);
  return true;
}

REG_PASS("WeightQuantBatchMatmulV2TransposeNZFusionPass", BUILT_IN_GRAPH_PASS,
         WeightQuantBatchMatmulV2TransposeNZFusionPass, FORBIDDEN_CLOSE);
}  // namespace fe
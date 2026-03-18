/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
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

#include "fixpipe_pre_quant_pass.h"
#include <algorithm>
#include <iostream>
#include <sstream>
#include "fixpipe_common.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "register/register_custom_pass.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/subgraph_boundary.h"
#include "graph/graph.h"
#include "graph/operator.h"
#include "graph/operator_factory.h"
#include "graph/tensor.h"
#include "graph/types.h"
using namespace ge;
using namespace fusion;

namespace fixpipe {

// 算子类型常量定义
const std::string FixPipePreQuantPass::kAscendDequant = "AscendDequant";
const std::string FixPipePreQuantPass::kAscendQuant = "AscendQuant";
const std::string FixPipePreQuantPass::kRelu = "Relu";
const std::string FixPipePreQuantPass::kRelu6 = "Relu6";
const std::string FixPipePreQuantPass::kLeakyRelu = "LeakyRelu";
const std::string FixPipePreQuantPass::kPRelu = "PRelu";
const std::string FixPipePreQuantPass::kVectorMulScalar = "VectorMulScalar";
const std::string FixPipePreQuantPass::kAttrScale = "scale";
const std::string FixPipePreQuantPass::kAttrOffset = "offset";
const std::string FixPipePreQuantPass::kAttrNegativeSlope = "negative_slope";
const std::string FixPipePreQuantPass::kAttrNeedJudgeDtype = "need_judge_dtype";
const std::string FixPipePreQuantPass::kAttrIsSingleOp = "_is_single_op";
const std::string FixPipePreQuantPass::kAttrDump = "_dump";
const std::string FixPipePreQuantPass::kValue = "value";
const std::string FixPipePreQuantPass::kConst = "Const";
const std::string FixPipePreQuantPass::kConstant = "Constant";

bool FixPipePreQuantPass::ReadConfig() {
  if (config_read_) {
    return true;
  }

  m_fixpipe_map_.clear();
  m_units_.clear();
  config_relus_.clear();

  std::map<std::string, std::vector<std::string>> depends_units;
  if (!FixpipeComm::ReadPlatFormConfig(false, m_units_, depends_units, m_fixpipe_map_)) {
    return false;
  }

  if (std::find(m_units_.begin(), m_units_.end(), kRreConv) == m_units_.end() ||
      std::find(m_units_.begin(), m_units_.end(), kRreAct) == m_units_.end()) {
    return false;
  }

  auto actunit_nodes_info = m_fixpipe_map_.find(kRreAct);
  if (actunit_nodes_info != m_fixpipe_map_.end()) {
    for (const auto &iter : actunit_nodes_info->second) {
      config_relus_.insert(iter.first);
    }
  }

  config_read_ = true;
  return true;
}

bool FixPipePreQuantPass::IsSupportCubeType(const std::string &node_type) const {
  return std::find(kSupportFixpipeCubeTypeVec.begin(), kSupportFixpipeCubeTypeVec.end(), node_type) !=
         kSupportFixpipeCubeTypeVec.end();
}

bool FixPipePreQuantPass::IsSupportReluType(const std::string &node_type) const {
  if (config_relus_.empty()) {
    return node_type == kRelu || node_type == kRelu6 || node_type == kLeakyRelu || node_type == kPRelu;
  }
  return config_relus_.count(node_type) > 0;
}

bool FixPipePreQuantPass::IsDumpableOp(const ge::GNodePtr &node) const {
  if (node == nullptr) {
    return false;
  }
  ge::AscendString attr_dump(kAttrDump.c_str());
  bool dump_flag = false;
  if (node->GetAttr(attr_dump, dump_flag) == ge::GRAPH_SUCCESS) {
    return dump_flag;
  }
  return false;
}

ge::GNodePtr FixPipePreQuantPass::GetMergeNodeByCube(const ge::GNodePtr &node) const {
  if (node == nullptr) {
    return nullptr;
  }
  return FixpipeComm::GetMergeNodeByCube(node);
}

bool FixPipePreQuantPass::FindDequantNode(const ge::GNodePtr &cube_node, ge::GNodePtr &dequant_node) const {
  if (cube_node == nullptr) {
    return false;
  }

  for (size_t i = 0; i < cube_node->GetOutputsSize(); ++i) {
    auto out_nodes = cube_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &out_node_pair : out_nodes) {
      ge::AscendString node_type;
      if (out_node_pair.first->GetType(node_type) == ge::GRAPH_SUCCESS) {
        std::string type_str(node_type.GetString());
        if (type_str == kAscendDequant) {
          dequant_node = out_node_pair.first;
          return true;
        }
      }
    }
  }
  return false;
}

bool FixPipePreQuantPass::CheckReluAttributes(const ge::GNodePtr &relu_node, 
                                               float quant_scale, 
                                               float offset) const {
  ge::AscendString relu_type;
  if (relu_node->GetType(relu_type) != ge::GRAPH_SUCCESS) {
    return false;
  }
  std::string relu_type_str(relu_type.GetString());

  if (relu_type_str == kLeakyRelu) {
    float negative_slope = 0.0f;
    ge::AscendString attr_negative_slope(kAttrNegativeSlope.c_str());
    (void)relu_node->GetAttr(attr_negative_slope, negative_slope);
    if (negative_slope < 0) {
      return false;
    }
  }

  if (relu_type_str == kPRelu) {
    auto relu_input1_pair = relu_node->GetInDataNodesAndPortIndexs(1);
    ge::GNodePtr relu_weight_node = relu_input1_pair.first;
    if (relu_weight_node == nullptr || !FixpipeComm::CheckConstValueData(relu_weight_node)) {
      return false;
    }
  }

  if (relu_type_str == kRelu6) {
    if (quant_scale * kRelu6Value + offset < 0) {
      return false;
    }
    if (FixpipeComm::IsTinyPlatform(kRelu6) && offset < 0) {
      return false;
    }
  }

  return true;
}

bool FixPipePreQuantPass::CheckQuantReluValue(const ge::GNodePtr &dequant_node, const ge::GNodePtr &relu_node,
                                               const ge::GNodePtr &quant_node,
                                               const ge::GNodePtr &dequant_scale_node) const {
  (void)dequant_scale_node;
  if (quant_node == nullptr) {
    return false;
  }

  if (dequant_node == nullptr || !FixpipeComm::CheckConstValueData(dequant_node)) {
    return false;
  }

  if (IsDumpableOp(quant_node)) {
    return false;
  }

  float quant_scale = 0.0f;
  float offset = 0.0f;
  ge::AscendString attr_scale(kAttrScale.c_str());
  ge::AscendString attr_offset(kAttrOffset.c_str());
  
  (void)quant_node->GetAttr(attr_scale, quant_scale);
  (void)quant_node->GetAttr(attr_offset, offset);

  if (quant_scale < 0) {
    return false;
  }

  if (relu_node != nullptr && !CheckReluAttributes(relu_node, quant_scale, offset)) {
    return false;
  }

  return true;
}

bool FixPipePreQuantPass::CheckOutputSizeLimit(const ge::GNodePtr &dequant_node) const {
  size_t out_data_nodes_size = 0;
  for (size_t i = 0; i < dequant_node->GetOutputsSize(); ++i) {
    out_data_nodes_size += dequant_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i)).size();
  }
  return out_data_nodes_size <= static_cast<size_t>(kFixpipeNodeLimited);
}

// 处理Relu输出 - 收集该Relu后面的所有Quant
bool FixPipePreQuantPass::ProcessReluOutputForMultiMatch(const ge::GNodePtr &dequant_node, 
                                                          const ge::GNodePtr &relu_node,
                                                          const std::string &relu_type_str, 
                                                          const ge::GNodePtr &dequant_scale_node,
                                                          std::vector<MatchResult> &relu_results) const {
  if (FixpipeComm::CheckEltwiseCycleExist(relu_node)) {
    return false;
  }

  // 获取PRelu的scale节点（如果需要）
  ge::GNodePtr relu_scale_node = nullptr;
  if (relu_type_str == kPRelu) {
    auto relu_input1_pair = relu_node->GetInDataNodesAndPortIndexs(1);
    relu_scale_node = relu_input1_pair.first;
  }

  // 遍历Relu的所有输出，收集所有Quant
  for (size_t j = 0; j < relu_node->GetOutputsSize(); ++j) {
    auto relu_out_nodes = relu_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(j));
    for (const auto &relu_out_pair : relu_out_nodes) {
      ge::GNodePtr quant_candidate = relu_out_pair.first;
      if (quant_candidate == nullptr) {
        continue;
      }

      ge::AscendString quant_type;
      if (quant_candidate->GetType(quant_type) != ge::GRAPH_SUCCESS) {
        continue;
      }
      std::string quant_type_str(quant_type.GetString());
      if (quant_type_str != kAscendQuant) {
        continue;
      }
      
      if (CheckQuantReluValue(dequant_node, relu_node, quant_candidate, dequant_scale_node)) {
        MatchResult result;
        result.relu_node = relu_node;
        result.quant_node = quant_candidate;
        result.relu_scale_node = relu_scale_node;
        relu_results.push_back(result);
      }
    }
  }
  
  return !relu_results.empty();
}

// 解析Dequant的输出 - 支持多匹配
bool FixPipePreQuantPass::ParseDequantOutputsForMultiMatch(const ge::GNodePtr &cube_node,
                                                            const ge::GNodePtr &dequant_node, 
                                                            DequantMatchResults &match_results) const {
  if (dequant_node == nullptr || cube_node == nullptr) {
    return false;
  }

  match_results.dequant_node = dequant_node;

  // 获取Dequant的scale节点（input1）
  if (FixpipeComm::CheckPeerOutNode(dequant_node, 1) != ge::GRAPH_SUCCESS) {
    return false;
  }
  
  auto scale_node_pair = dequant_node->GetInDataNodesAndPortIndexs(1);
  match_results.dequant_scale_node = scale_node_pair.first;

  // 检查输出数量限制
  if (!CheckOutputSizeLimit(dequant_node)) {
    return false;
  }

  // 遍历所有输出节点
  for (size_t i = 0; i < dequant_node->GetOutputsSize(); ++i) {
    auto out_nodes = dequant_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &out_node_pair : out_nodes) {
      ge::GNodePtr next_node = out_node_pair.first;
      if (next_node == nullptr) {
        continue;
      }

      ge::AscendString node_type;
      if (next_node->GetType(node_type) != ge::GRAPH_SUCCESS) {
        continue;
      }
      std::string type_str(node_type.GetString());

      // 情况1: 直接是Quant
      if (type_str == kAscendQuant) {
        if (CheckQuantReluValue(dequant_node, nullptr, next_node, match_results.dequant_scale_node)) {
          MatchResult result;
          result.cube_node = cube_node;
          result.dequant_node = dequant_node;
          result.relu_node = nullptr;
          result.quant_node = next_node;
          result.dequant_scale_node = match_results.dequant_scale_node;
          match_results.quants.push_back(result);
        }
      }
      // 情况2: 是Relu类型
      else if (IsSupportReluType(type_str)) {
        std::vector<MatchResult> relu_quant_results;
        if (ProcessReluOutputForMultiMatch(dequant_node, next_node, type_str, 
                                            match_results.dequant_scale_node, relu_quant_results)) {
          // 设置cube_node和dequant_node
          for (auto &res : relu_quant_results) {
            res.cube_node = cube_node;
            res.dequant_node = dequant_node;
            res.dequant_scale_node = match_results.dequant_scale_node;
          }
          match_results.relus[next_node] = relu_quant_results;
        }
      }
      // 情况3: 其他类型，检查环
      else if (FixpipeComm::CheckEltwiseCycleExist(dequant_node)) {
        return false;
      }
    }
  }

  // 至少要有匹配结果
  return !match_results.quants.empty() || !match_results.relus.empty();
}

// 检查多输出节点条件 - 恢复完整逻辑
bool FixPipePreQuantPass::JudgeMultiOutNodeForMultiMatch(const ge::GNodePtr &cube_node,
                                                          const DequantMatchResults &match_results) const {
  if (cube_node == nullptr || match_results.dequant_node == nullptr) {
    return false;
  }

  // 1. 检查每个Relu的多输出限制
  for (const auto &relu_pair : match_results.relus) {
    const ge::GNodePtr &relu_node = relu_pair.first;
    const std::vector<MatchResult> &relu_quant_nodes = relu_pair.second;
    
    size_t relu_out_size = 0;
    for (size_t i = 0; i < relu_node->GetOutputsSize(); ++i) {
      relu_out_size += relu_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i)).size();
    }
    
    if (relu_out_size > static_cast<size_t>(kMultiOutReluLimit) && relu_quant_nodes.size() > 1) {
      return false;
    }
  }

  // 2. 检查Cube是否支持多输出
  if (FixpipeComm::CheckFixpipeAbilityAttr(cube_node, FixpipeAbilityType::SupportMultipleOutput)) {
    return true;
  }

  // 3. 详细的大小检查（与FE保持一致）
  size_t quants_size = match_results.quants.size();
  size_t relus_size = match_results.relus.size();
  
  // quants和relus不能同时为空
  if (quants_size == 0 && relus_size == 0) {
    return false;
  }

  // 与FE严格保持一致：quants + relus 总数不能超过1
  if (quants_size + relus_size > 1) {
    return false;
  }

  // 不支持同时有quants和relus（已被上面检查覆盖，保留作为保险）
  if (quants_size > 0 && relus_size > 0) {
    return false;
  }

  // 检查Dequant的输出数量
  size_t dequant_out_size = 0;
  for (size_t i = 0; i < match_results.dequant_node->GetOutputsSize(); ++i) {
    dequant_out_size += match_results.dequant_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i)).size();
  }

  // 如果是直接Quant模式
  if (quants_size > 0) {
    // Dequant输出必须全部匹配
    if (quants_size != dequant_out_size) {
      return false;
    }
    // 目前只支持单个Quant
    if (quants_size != 1) {
      return false;
    }
  }

  // 如果是Relu+Quant模式
  if (relus_size > 0) {
    // 目前只支持单个Relu
    if (relus_size != 1) {
      return false;
    }
    // Dequant输出必须等于Relu数量
    if (relus_size != dequant_out_size) {
      return false;
    }
    
    // 检查每个Relu的输出
    for (const auto &relu_pair : match_results.relus) {
      const ge::GNodePtr &relu_node = relu_pair.first;
      const std::vector<MatchResult> &quant_nodes = relu_pair.second;
      
      size_t relu_out_size = 0;
      for (size_t i = 0; i < relu_node->GetOutputsSize(); ++i) {
        relu_out_size += relu_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i)).size();
      }
      
      // Relu输出必须全部匹配到Quant
      if (quant_nodes.size() != relu_out_size) {
        return false;
      }
      // 目前只支持单个Quant per Relu
      if (quant_nodes.size() != 1) {
        return false;
      }
    }
  }

  return true;
}

// 检查Conv2D和Relu交换限制 - 针对多匹配
bool FixPipePreQuantPass::CheckConv2DReluSwapForbiddenForMultiMatch(const ge::GNodePtr &cube_node,
                                                                     const DequantMatchResults &match_results) const {
  if (cube_node == nullptr) {
    return false;
  }

  ge::graphStatus status = FixpipeComm::GetConv2DReluSwapForbiddenFlag(cube_node);
  if (status == ge::GRAPH_NOT_CHANGED) {
    // 平台信息获取失败或允许交换
    return true;
  }

  // 禁止交换时，检查所有Relu类型
  if (status == ge::GRAPH_SUCCESS) {
    for (const auto &relu_pair : match_results.relus) {
      const ge::GNodePtr &relu_node = relu_pair.first;
      ge::AscendString relu_type;
      if (relu_node->GetType(relu_type) == ge::GRAPH_SUCCESS) {
        std::string type_str(relu_type.GetString());
        if (type_str != kRelu && type_str != kLeakyRelu) {
          return false;
        }
      }
    }
  }

  return true;
}

bool FixPipePreQuantPass::CheckFusionCondition(const MatchResult &match_result) const {
  if (match_result.cube_node == nullptr || match_result.dequant_node == nullptr ||
      match_result.quant_node == nullptr) {
    return false;
  }

  // 检查Cube节点的Fixpipe能力
  if (FixpipeComm::GetFixpipeUtilFuncSupportFlag(match_result.cube_node) != ge::GRAPH_SUCCESS) {
    return false;
  }

  return true;
}

void FixPipePreQuantPass::RecordFusionAttr(const std::vector<ge::GNodePtr> &original_nodes, 
                                            const ge::GNodePtr &new_node) {
  (void)original_nodes;
  (void)new_node;
  // 属性记录在GE框架下通过其他方式实现，此处保留接口
}

bool FixPipePreQuantPass::PrepareFusionParams(const MatchResult &match_result,
                                               FusionParams &params) const {
  if (match_result.dequant_node == nullptr || match_result.quant_node == nullptr) {
    return false;
  }

  params.dequant_node = match_result.dequant_node;
  params.relu_node = match_result.relu_node;
  params.quant_node = match_result.quant_node;

  ge::AscendString attr_scale(kAttrScale.c_str());
  ge::AscendString attr_offset(kAttrOffset.c_str());
  if (match_result.quant_node->GetAttr(attr_scale, params.quant_scale) != ge::GRAPH_SUCCESS ||
      match_result.quant_node->GetAttr(attr_offset, params.offset) != ge::GRAPH_SUCCESS) {
    return false;
  }

  if (match_result.quant_node->GetOutputDesc(0, params.quant_output_desc) != ge::GRAPH_SUCCESS) {
    return false;
  }

  if (match_result.dequant_node->GetInputDesc(0, params.dequant_input_desc0) != ge::GRAPH_SUCCESS ||
      match_result.dequant_node->GetInputDesc(1, params.dequant_input_desc1) != ge::GRAPH_SUCCESS) {
    return false;
  }

  (void)match_result.dequant_node->GetName(params.dequant_name);
  return true;
}

void FixPipePreQuantPass::BuildSubgraphBoundaryInputs(
    const FusionParams &params,
    const MatchResult &match_result,
    std::vector<ge::fusion::SubgraphInput> &subgraph_inputs) const {
  std::vector<ge::fusion::NodeIo> input0_nodes;
  ge::fusion::NodeIo dequant_input0{*params.dequant_node, 0};
  input0_nodes.push_back(dequant_input0);
  subgraph_inputs.emplace_back(input0_nodes);

  std::vector<ge::fusion::NodeIo> input1_nodes;
  ge::fusion::NodeIo dequant_input1{*params.dequant_node, 1};
  input1_nodes.push_back(dequant_input1);
  subgraph_inputs.emplace_back(input1_nodes);

  if (params.relu_node != nullptr && match_result.relu_scale_node != nullptr) {
    ge::AscendString relu_type;
    (void)params.relu_node->GetType(relu_type);
    if (std::string(relu_type.GetString()) == kPRelu) {
      std::vector<ge::fusion::NodeIo> input2_nodes;
      ge::fusion::NodeIo relu_input1{*params.relu_node, 1};
      input2_nodes.push_back(relu_input1);
      subgraph_inputs.emplace_back(input2_nodes);
    }
  }
}

bool FixPipePreQuantPass::CreateVectorMulScalar(
    const FusionParams &params, ge::Operator &vector_mul_op) const {
  std::string vector_mul_name = std::string(params.dequant_name.GetString()) + "_vector_mul_0";
  vector_mul_op = ge::OperatorFactory::CreateOperator(
      vector_mul_name.c_str(), kVectorMulScalar.c_str());
  
  vector_mul_op.SetAttr(kAttrIsSingleOp.c_str(), true);
  vector_mul_op.SetAttr(kAttrScale.c_str(), params.quant_scale);
  
  ge::TensorDesc vector_mul_output_desc = params.dequant_input_desc1;
  vector_mul_output_desc.SetDataType(ge::DT_FLOAT);
  vector_mul_op.UpdateInputDesc("x1", params.dequant_input_desc1);
  vector_mul_op.UpdateOutputDesc("y", vector_mul_output_desc);
  return true;
}

bool FixPipePreQuantPass::CreateEnhancedDequant(
    const FusionParams &params, ge::Operator &enhanced_dequant_op) const {
  std::string enhanced_dequant_name = std::string(params.dequant_name.GetString()) + "_requant_0";
  enhanced_dequant_op = ge::OperatorFactory::CreateOperator(
      enhanced_dequant_name.c_str(), kAscendDequant.c_str());
  
  enhanced_dequant_op.SetAttr(kAttrNeedJudgeDtype.c_str(), true);
  enhanced_dequant_op.SetAttr(kAttrScale.c_str(), params.quant_scale);
  enhanced_dequant_op.SetAttr(kAttrOffset.c_str(), params.offset);
  enhanced_dequant_op.UpdateInputDesc("x", params.dequant_input_desc0);
  
  ge::TensorDesc enhanced_dequant_input1_desc = params.dequant_input_desc1;
  enhanced_dequant_input1_desc.SetDataType(ge::DT_FLOAT);
  enhanced_dequant_op.UpdateInputDesc("deq_scale", enhanced_dequant_input1_desc);
  enhanced_dequant_op.UpdateOutputDesc("y", params.quant_output_desc);
  return true;
}

bool FixPipePreQuantPass::CreateNewReluIfNeeded(
    const FusionParams &params, ge::Operator &new_relu_op, bool &has_relu) const {
  has_relu = false;
  if (params.relu_node == nullptr) {
    return true;
  }

  ge::AscendString relu_type;
  (void)params.relu_node->GetType(relu_type);
  std::string relu_type_str(relu_type.GetString());
  
  std::string new_relu_name = std::string(params.dequant_name.GetString()) + "_" + relu_type_str + "_requant_0";
  new_relu_op = ge::OperatorFactory::CreateOperator(new_relu_name.c_str(), relu_type_str.c_str());
  new_relu_op.SetAttr(kAttrNeedJudgeDtype.c_str(), true);
  
  if (relu_type_str == kLeakyRelu) {
    float negative_slope = 0.0f;
    ge::AscendString attr_negative_slope(kAttrNegativeSlope.c_str());
    if (params.relu_node->GetAttr(attr_negative_slope, negative_slope) == ge::GRAPH_SUCCESS) {
      new_relu_op.SetAttr(kAttrNegativeSlope.c_str(), negative_slope);
    }
  }

  new_relu_op.UpdateInputDesc("x", params.quant_output_desc);
  new_relu_op.UpdateOutputDesc("y", params.quant_output_desc);

  if (relu_type_str == kPRelu) {
    ge::TensorDesc relu_input1_desc;
    if (params.relu_node->GetInputDesc(1, relu_input1_desc) == ge::GRAPH_SUCCESS) {
      new_relu_op.UpdateInputDesc("weight", relu_input1_desc);
    }
  }

  has_relu = true;
  return true;
}

ge::graphStatus FixPipePreQuantPass::BuildAndConnectReplacementGraph(
    const FusionParams &params,
    const ge::Operator &vector_mul_op,
    const ge::Operator &enhanced_dequant_op,
    const ge::Operator &new_relu_op,
    bool has_relu,
    ge::fusion::SubgraphBoundary &boundary) const {
  ge::Graph replacement_graph("replacement");
  
  ge::GNode vector_mul_node = replacement_graph.AddNodeByOp(vector_mul_op);
  ge::GNode enhanced_dequant_node = replacement_graph.AddNodeByOp(enhanced_dequant_op);
  
  ge::GNode new_relu_node;
  if (has_relu) {
    new_relu_node = replacement_graph.AddNodeByOp(new_relu_op);
  }

  ge::graphStatus edge_status = replacement_graph.AddDataEdge(
      vector_mul_node, 0, enhanced_dequant_node, 1);
  if (edge_status != ge::GRAPH_SUCCESS) {
    std::cerr << "FixPipePreQuantPass: Failed to add edge VectorMulScalar -> EnhancedDequant" << std::endl;
    return edge_status;
  }
  
  if (has_relu) {
    edge_status = replacement_graph.AddDataEdge(
        enhanced_dequant_node, 0, new_relu_node, 0);
    if (edge_status != ge::GRAPH_SUCCESS) {
      std::cerr << "FixPipePreQuantPass: Failed to add edge EnhancedDequant -> NewRelu" << std::endl;
      return edge_status;
    }
  }

  ge::Status status = ge::fusion::SubgraphRewriter::Replace(boundary, replacement_graph);
  if (status != ge::GRAPH_SUCCESS) {
    std::cerr << "FixPipePreQuantPass: SubgraphRewriter::Replace failed" << std::endl;
    return status;
  }

  return ge::GRAPH_SUCCESS;
}

// 执行融合 - 针对单个匹配
ge::graphStatus FixPipePreQuantPass::DoFusionForSingleMatch(ge::GraphPtr &graph, 
                                                             const MatchResult &match_result,
                                                             int match_index) {
  if (graph == nullptr) {
    return ge::GRAPH_PARAM_INVALID;
  }

  FusionParams params;
  if (!PrepareFusionParams(match_result, params)) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // 修改节点名称以区分多个融合
  std::string original_name(params.dequant_name.GetString());
  std::string new_name = original_name + "_" + std::to_string(match_index);
  params.dequant_name = ge::AscendString(new_name.c_str());

  std::vector<ge::fusion::SubgraphInput> subgraph_inputs;
  BuildSubgraphBoundaryInputs(params, match_result, subgraph_inputs);

  std::vector<ge::fusion::SubgraphOutput> subgraph_outputs;
  subgraph_outputs.emplace_back(ge::fusion::NodeIo{*params.quant_node, 0});

  ge::fusion::SubgraphBoundary boundary(subgraph_inputs, subgraph_outputs);

  ge::Operator vector_mul_op;
  CreateVectorMulScalar(params, vector_mul_op);

  ge::Operator enhanced_dequant_op;
  CreateEnhancedDequant(params, enhanced_dequant_op);

  ge::Operator new_relu_op;
  bool has_relu = false;
  CreateNewReluIfNeeded(params, new_relu_op, has_relu);

  return BuildAndConnectReplacementGraph(params, vector_mul_op, enhanced_dequant_op, 
                                          new_relu_op, has_relu, boundary);
}

// 执行融合 - 处理所有匹配
ge::graphStatus FixPipePreQuantPass::DoFusionForAllMatches(ge::GraphPtr &graph,
                                                            const ge::GNodePtr &cube_node,
                                                            const DequantMatchResults &match_results,
                                                            bool &any_fusion) {
  any_fusion = false;
  int match_index = 0;

  // 处理直接连接的Quant
  for (const auto &quant_match : match_results.quants) {
    if (!CheckFusionCondition(quant_match)) {
      continue;
    }

    ge::graphStatus status = DoFusionForSingleMatch(graph, quant_match, match_index++);
    if (status == ge::GRAPH_SUCCESS) {
      any_fusion = true;
    } else if (status != ge::GRAPH_NOT_CHANGED) {
      std::cerr << "FixPipePreQuantPass: Fusion failed for quant match" << std::endl;
    }
  }

  // 处理Relu+Quant链
  for (const auto &relu_pair : match_results.relus) {
    for (const auto &relu_match : relu_pair.second) {
      if (!CheckFusionCondition(relu_match)) {
        continue;
      }

      ge::graphStatus status = DoFusionForSingleMatch(graph, relu_match, match_index++);
      if (status == ge::GRAPH_SUCCESS) {
        any_fusion = true;
      } else if (status != ge::GRAPH_NOT_CHANGED) {
        std::cerr << "FixPipePreQuantPass: Fusion failed for relu match" << std::endl;
      }
    }
  }

  return any_fusion ? ge::GRAPH_SUCCESS : ge::GRAPH_NOT_CHANGED;
}

ge::graphStatus FixPipePreQuantPass::Run(ge::GraphPtr &graph, ge::CustomPassContext &pass_context) {
  (void)pass_context;

  if (graph == nullptr) {
    std::cerr << "FixPipePreQuantPass: graph is nullptr" << std::endl;
    return ge::GRAPH_PARAM_INVALID;
  }

  if (!ReadConfig()) {
    return ge::GRAPH_NOT_CHANGED;
  }

  std::vector<ge::GNode> all_nodes = graph->GetDirectNode();
  bool any_fusion = false;

  for (auto &node : all_nodes) {
    ge::AscendString node_type;
    if (node.GetType(node_type) != ge::GRAPH_SUCCESS) {
      continue;
    }

    std::string type_str(node_type.GetString());

    // 检查是否是支持的Cube类型
    if (!IsSupportCubeType(type_str)) {
      continue;
    }

    // 获取对应的Merge节点（如果有）
    ge::GNodePtr node_ptr = std::make_shared<ge::GNode>(node);
    ge::GNodePtr head_node = GetMergeNodeByCube(node_ptr);
    if (head_node == nullptr) {
      head_node = node_ptr;
    }

    // 查找Dequant节点
    ge::GNodePtr dequant_node;
    if (!FindDequantNode(head_node, dequant_node)) {
      continue;
    }

    // 解析Dequant的输出，收集所有Quant或Relu+Quant模式
    DequantMatchResults match_results;
    if (!ParseDequantOutputsForMultiMatch(head_node, dequant_node, match_results)) {
      continue;
    }

    // 检查多输出节点条件
    if (!JudgeMultiOutNodeForMultiMatch(head_node, match_results)) {
      continue;
    }

    // 检查Conv2D和Relu交换限制
    if (!CheckConv2DReluSwapForbiddenForMultiMatch(head_node, match_results)) {
      continue;
    }

    // 执行所有融合
    bool cube_fusion = false;
    ge::graphStatus status = DoFusionForAllMatches(graph, head_node, match_results, cube_fusion);
    if (cube_fusion) {
      any_fusion = true;
    }
  }

  return any_fusion ? ge::GRAPH_SUCCESS : ge::GRAPH_NOT_CHANGED;
}

// 注册Pass
REG_FUSION_PASS(FixPipePreQuantPass).Stage(CustomPassStage::kCompatibleInherited);

}  // namespace fixpipe

#include <unordered_set>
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

#include "fixpipe_relu_quant_pass.h"

#include <atomic>
#include <iostream>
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
const std::string FixPipeReluQuantPass::kRelu = "Relu";
const std::string FixPipeReluQuantPass::kRelu6 = "Relu6";
const std::string FixPipeReluQuantPass::kLeakyRelu = "LeakyRelu";
const std::string FixPipeReluQuantPass::kPRelu = "PRelu";
const std::string FixPipeReluQuantPass::kAscendQuant = "AscendQuant";
const std::string FixPipeReluQuantPass::kAttrScale = "scale";
const std::string FixPipeReluQuantPass::kAttrOffset = "offset";
const std::string FixPipeReluQuantPass::kAttrNegativeSlope = "negative_slope";
const std::string FixPipeReluQuantPass::kAttrNeedJudgeDtype = "need_judge_dtype";
const std::string FixPipeReluQuantPass::kAttrSqrtMode = "sqrt_mode";

// 静态原子计数器，用于生成唯一ID
static std::atomic<uint64_t> g_atomic_id{0};

uint64_t FixPipeReluQuantPass::GetAtomicId() {
  return g_atomic_id.fetch_add(1);
}

bool FixPipeReluQuantPass::IsSupportCubeType(const std::string &node_type) const {
  return std::find(kSupportFixpipeCubeTypeVec.begin(), kSupportFixpipeCubeTypeVec.end(), node_type) !=
         kSupportFixpipeCubeTypeVec.end();
}

bool FixPipeReluQuantPass::IsSupportReluType(const std::string &node_type) const {
  return node_type == kRelu || node_type == kRelu6 || node_type == kLeakyRelu || node_type == kPRelu;
}

bool FixPipeReluQuantPass::CheckQuantReluValue(const ge::GNodePtr &relu_node, const ge::GNodePtr &quant_node) const {
  if (quant_node == nullptr) {
    return false;
  }

  // 获取Quant节点的scale和offset
  float quant_scale = 0.0f;
  float offset = 0.0f;
  ge::AscendString attr_scale(kAttrScale.c_str());
  ge::AscendString attr_offset(kAttrOffset.c_str());

  (void)quant_node->GetAttr(attr_scale, quant_scale);
  (void)quant_node->GetAttr(attr_offset, offset);

  // scale必须大于等于0
  if (quant_scale < 0) {
    return false;
  }

  // 如果有Relu节点，检查Relu类型和相关属性
  if (relu_node != nullptr) {
    ge::AscendString relu_type;
    if (relu_node->GetType(relu_type) != ge::GRAPH_SUCCESS) {
      return false;
    }
    std::string relu_type_str(relu_type.GetString());

    // LeakyRelu需要检查negative_slope
    if (relu_type_str == kLeakyRelu) {
      float negative_slope = 0.0f;
      ge::AscendString attr_negative_slope(kAttrNegativeSlope.c_str());
      (void)relu_node->GetAttr(attr_negative_slope, negative_slope);
      if (negative_slope < 0) {
        return false;
      }
    }

    // PRelu需要检查常量值（检查input1对端节点，即weight输入）
    if (relu_type_str == kPRelu) {
      // 获取PRelu的weight输入节点
      if (FixpipeComm::CheckPeerOutNode(relu_node, 1) != ge::GRAPH_SUCCESS) {
        return false;
      }
      auto relu_input1_pair = relu_node->GetInDataNodesAndPortIndexs(1);
      ge::GNodePtr relu_weight_node = relu_input1_pair.first;
      if (relu_weight_node == nullptr || !FixpipeComm::CheckConstValueData(relu_weight_node)) {
        return false;
      }
    }

    // Relu6需要检查scale*6+offset >= 0
    if (relu_type_str == kRelu6) {
      if (quant_scale * kRelu6Value + offset < 0) {
        return false;
      }
    }
  }

  return true;
}

ge::GNodePtr FixPipeReluQuantPass::FindQuantTargetNode(
    const ge::GNodePtr &quant_node,
    const std::unordered_map<ge::GNodePtr, ge::GNodePtr> &target_map) const {
  float ori_scale = 1.0f;
  float scale = 1.0f;
  float ori_offset = 0.0f;
  float offset = 0.0f;
  bool ori_sqrt_mode = false;
  bool sqrt_mode = false;

  ge::TensorDesc ori_output_desc;
  if (quant_node->GetOutputDesc(0, ori_output_desc) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }
  ge::DataType ori_data_type = ori_output_desc.GetDataType();

  ge::AscendString attr_scale(kAttrScale.c_str());
  ge::AscendString attr_offset(kAttrOffset.c_str());
  ge::AscendString attr_sqrt_mode(kAttrSqrtMode.c_str());

  (void)quant_node->GetAttr(attr_scale, ori_scale);
  (void)quant_node->GetAttr(attr_offset, ori_offset);
  (void)quant_node->GetAttr(attr_sqrt_mode, ori_sqrt_mode);

  for (const auto &item : target_map) {
    ge::TensorDesc output_desc;
    if (item.first->GetOutputDesc(0, output_desc) != ge::GRAPH_SUCCESS) {
      continue;
    }
    ge::DataType data_type = output_desc.GetDataType();

    (void)item.first->GetAttr(attr_scale, scale);
    (void)item.first->GetAttr(attr_offset, offset);
    (void)item.first->GetAttr(attr_sqrt_mode, sqrt_mode);

    auto float_equal = [](float a, float b) -> bool {
      const float epsilon = 1e-6f;
      return std::abs(a - b) < epsilon;
    };

    if (float_equal(ori_scale, scale) && float_equal(ori_offset, offset) && (ori_sqrt_mode == sqrt_mode) &&
        (ori_data_type == data_type)) {
      return item.second;
    }
  }
  return nullptr;
}

ge::graphStatus FixPipeReluQuantPass::RelinkEdge(
    ge::GraphPtr &graph,
    const ge::GNodePtr &cube_node, const ge::GNodePtr &relu_node,
    const ge::GNodePtr &quant_node, const ge::GNodePtr &new_relu_node) const {
  if (graph == nullptr || cube_node == nullptr || relu_node == nullptr || 
      quant_node == nullptr || new_relu_node == nullptr) {
    return ge::GRAPH_FAILED;
  }

  // 1. 断开 Relu -> Quant
  (void)graph->RemoveEdge(*relu_node, 0, *quant_node, 0);

  // 2. 建立 Cube -> Quant
  (void)graph->AddDataEdge(*cube_node, 0, *quant_node, 0);

  // 3. Quant的后继改为从NewRelu取数
  for (size_t i = 0; i < quant_node->GetOutputsSize(); ++i) {
    auto out_nodes = quant_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &out_pair : out_nodes) {
      ge::GNodePtr dst_node = out_pair.first;
      int32_t dst_port = out_pair.second;
      if (dst_node != nullptr) {
        (void)graph->RemoveEdge(*quant_node, static_cast<int32_t>(i), *dst_node, dst_port);
        (void)graph->AddDataEdge(*new_relu_node, 0, *dst_node, dst_port);
      }
    }
  }

  // 4. Quant -> NewRelu
  (void)graph->AddDataEdge(*quant_node, 0, *new_relu_node, 0);

  // 5. PRelu时复制weight输入
  ge::AscendString relu_type;
  (void)relu_node->GetType(relu_type);
  if (std::string(relu_type.GetString()) == kPRelu) {
    auto relu_input1_pair = relu_node->GetInDataNodesAndPortIndexs(1);
    ge::GNodePtr relu_weight_node = relu_input1_pair.first;
    if (relu_weight_node != nullptr) {
      (void)graph->AddDataEdge(*relu_weight_node, relu_input1_pair.second, *new_relu_node, 1);
    }
  }

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus FixPipeReluQuantPass::DeleteQuantNode(
    ge::GraphPtr &graph,
    const ge::GNodePtr &quant_node,
    const ge::GNodePtr &target_node) const {
  if (graph == nullptr || quant_node == nullptr || target_node == nullptr) {
    return ge::GRAPH_PARAM_INVALID;
  }

  for (size_t i = 0; i < quant_node->GetOutputsSize(); ++i) {
    auto out_nodes = quant_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &out_pair : out_nodes) {
      ge::GNodePtr dst_node = out_pair.first;
      int32_t dst_port = out_pair.second;
      if (dst_node != nullptr) {
        (void)graph->RemoveEdge(*quant_node, static_cast<int32_t>(i), *dst_node, dst_port);
        (void)graph->AddDataEdge(*target_node, 0, *dst_node, dst_port);
      }
    }
  }

  if (graph->RemoveNode(*quant_node) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}

ge::GNodePtr FixPipeReluQuantPass::CreateReluNode(
    ge::GraphPtr &graph,
    const ge::GNodePtr &relu_node,
    const ge::GNodePtr &quant_node) const {
  if (relu_node == nullptr || quant_node == nullptr || graph == nullptr) {
    return nullptr;
  }

  // 获取Relu节点类型
  ge::AscendString relu_type;
  if (relu_node->GetType(relu_type) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }
  std::string relu_type_str(relu_type.GetString());

  // 获取Quant的输出描述
  ge::TensorDesc quant_output_desc;
  if (quant_node->GetOutputDesc(0, quant_output_desc) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }

  // 获取原Relu名称
  ge::AscendString relu_name_ascend;
  (void)relu_node->GetName(relu_name_ascend);
  std::string relu_name(relu_name_ascend.GetString());

  // 生成新Relu节点名称
  std::string new_relu_name = relu_name + "_fixpipe_" + std::to_string(GetAtomicId());
  if (new_relu_name.size() > kMaxOpNameLen) {
    new_relu_name = relu_type_str + "_fixpipe_" + std::to_string(GetAtomicId());
  }

  // 创建新Relu算子
  ge::Operator new_relu_op = ge::OperatorFactory::CreateOperator(
      new_relu_name.c_str(), relu_type_str.c_str());

  // 设置need_judge_dtype属性
  new_relu_op.SetAttr(kAttrNeedJudgeDtype.c_str(), true);

  // 复制LeakyRelu的negative_slope属性
  if (relu_type_str == kLeakyRelu) {
    float negative_slope = 0.0f;
    ge::AscendString attr_negative_slope(kAttrNegativeSlope.c_str());
    if (relu_node->GetAttr(attr_negative_slope, negative_slope) == ge::GRAPH_SUCCESS) {
      new_relu_op.SetAttr(kAttrNegativeSlope.c_str(), negative_slope);
    }
  }

  // 设置输入输出描述
  new_relu_op.UpdateInputDesc("x", quant_output_desc);
  new_relu_op.UpdateOutputDesc("y", quant_output_desc);

  // 如果是PRelu，设置weight输入描述
  if (relu_type_str == kPRelu) {
    ge::TensorDesc relu_input1_desc;
    if (relu_node->GetInputDesc(1, relu_input1_desc) == ge::GRAPH_SUCCESS) {
      new_relu_op.UpdateInputDesc("weight", relu_input1_desc);
    }
  }

  // 添加节点到图
  ge::GNode new_relu_gnode = graph->AddNodeByOp(new_relu_op);

  // 返回GNode的shared_ptr包装
  return std::make_shared<ge::GNode>(new_relu_gnode);
}

ge::graphStatus FixPipeReluQuantPass::DoFusion(
    ge::GraphPtr &graph,
    const MatchResult &match_result,
    std::unordered_map<ge::GNodePtr, ge::GNodePtr> &target_map) const {
  const auto &cube_node = match_result.cube_node;
  const auto &relu_node = match_result.relu_node;
  const auto &quant_node = match_result.quant_node;

  if (cube_node == nullptr || relu_node == nullptr || quant_node == nullptr) {
    return ge::GRAPH_PARAM_INVALID;
  }

  auto existing_target = FindQuantTargetNode(quant_node, target_map);
  if (existing_target != nullptr) {
    if (DeleteQuantNode(graph, quant_node, existing_target) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
  }

  auto new_relu_node = CreateReluNode(graph, relu_node, quant_node);
  if (new_relu_node == nullptr) {
    return ge::GRAPH_FAILED;
  }

  if (RelinkEdge(graph, cube_node, relu_node, quant_node, new_relu_node) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  target_map[quant_node] = new_relu_node;

  size_t relu_out_count = 0;
  for (size_t i = 0; i < relu_node->GetOutputsSize(); ++i) {
    relu_out_count += relu_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i)).size();
  }
  if (relu_out_count == 0) {
    (void)graph->RemoveNode(*relu_node);
  }

  return ge::GRAPH_SUCCESS;
}

bool FixPipeReluQuantPass::CheckReluNode(const ge::GNodePtr &relu_node, std::string &relu_type_str) const {
  if (relu_node == nullptr) {
    return false;
  }

  ge::AscendString relu_type;
  if (relu_node->GetType(relu_type) != ge::GRAPH_SUCCESS) {
    return false;
  }
  
  relu_type_str = relu_type.GetString();
  if (!IsSupportReluType(relu_type_str)) {
    return false;
  }

  if (config_relus_.find(relu_type_str) == config_relus_.end()) {
    return false;
  }

  if (FixpipeComm::CheckEltwiseCycleExist(relu_node)) {
    return false;
  }

  return true;
}

bool FixPipeReluQuantPass::ProcessReluOutput(
    const ge::GNodePtr &cube_node,
    const ge::GNodePtr &relu_node,
    std::vector<MatchResult> &match_results) const {
  bool found = false;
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

      if (!CheckQuantReluValue(relu_node, quant_candidate)) {
        continue;
      }

      MatchResult match_result;
      match_result.cube_node = cube_node;
      match_result.relu_node = relu_node;
      match_result.quant_node = quant_candidate;
      match_results.push_back(match_result);
      found = true;
    }
  }
  return found;
}

bool FixPipeReluQuantPass::FindReluQuantPattern(
    const ge::GNodePtr &cube_node,
    std::vector<MatchResult> &match_results) const {
  if (cube_node == nullptr) {
    return false;
  }

  bool found = false;
  for (size_t i = 0; i < cube_node->GetOutputsSize(); ++i) {
    auto out_nodes = cube_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &out_node_pair : out_nodes) {
      ge::GNodePtr relu_node = out_node_pair.first;
      std::string relu_type_str;
      
      if (!CheckReluNode(relu_node, relu_type_str)) {
        continue;
      }

      if (ProcessReluOutput(cube_node, relu_node, match_results)) {
        found = true;
      }
    }
  }

  return found;
}

bool FixPipeReluQuantPass::JudgeMultiOutNode(
    const ge::GNodePtr &cube_node,
    const ge::GNodePtr &relu_node) const {
  if (cube_node == nullptr || relu_node == nullptr) {
    return false;
  }

  size_t relu_out_size = 0;
  for (size_t i = 0; i < relu_node->GetOutputsSize(); ++i) {
    relu_out_size += relu_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i)).size();
  }

  if (relu_out_size > 1) {
    size_t cube_out_size = 0;
    for (size_t i = 0; i < cube_node->GetOutputsSize(); ++i) {
      cube_out_size += cube_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i)).size();
    }
    if (cube_out_size > 1) {
      return false;
    }
  }

  if (cube_node->GetOutputsSize() > 1 || relu_out_size > 1) {
    if (!FixpipeComm::CheckFixpipeAbilityAttr(cube_node, FixpipeAbilityType::SupportMultipleOutput)) {
      return false;
    }
  }

  return true;
}

bool FixPipeReluQuantPass::CheckFusionCondition(
    const MatchResult &match_result) const {
  const auto &cube_node = match_result.cube_node;
  const auto &relu_node = match_result.relu_node;

  if (cube_node == nullptr || relu_node == nullptr) {
    return false;
  }

  if (FixpipeComm::GetFixpipeUtilFuncSupportFlag(cube_node) != ge::GRAPH_SUCCESS) {
    return false;
  }

  ge::graphStatus status = FixpipeComm::GetConv2DReluSwapForbiddenFlag(cube_node);
  if (status == ge::GRAPH_SUCCESS) {
    ge::AscendString relu_type;
    if (relu_node->GetType(relu_type) == ge::GRAPH_SUCCESS) {
      std::string type_str(relu_type.GetString());
      if (type_str != kRelu && type_str != kLeakyRelu) {
        return false;
      }
    }
  }

  if (!JudgeMultiOutNode(cube_node, relu_node)) {
    return false;
  }

  return true;
}

bool FixPipeReluQuantPass::ReadConfig(ge::CustomPassContext &pass_context) {
  (void)pass_context;
  
  if (config_read_) {
    return true;
  }

  m_fixpipe_map_.clear();
  m_units_.clear();
  config_relus_.clear();

  std::map<std::string, std::vector<std::string>> depends_units;
  if (!FixpipeComm::ReadPlatFormConfig(false, m_units_, depends_units, m_fixpipe_map_)) {
    config_relus_ = {kRelu, kRelu6, kLeakyRelu, kPRelu};
    config_read_ = true;
    return true;
  }

  if (std::find(m_units_.begin(), m_units_.end(), kRreAct) == m_units_.end()) {
    config_relus_ = {kRelu, kRelu6, kLeakyRelu, kPRelu};
    config_read_ = true;
    return true;
  }

  auto actunit_nodes_info = m_fixpipe_map_.find(kRreAct);
  if (actunit_nodes_info != m_fixpipe_map_.end()) {
    for (const auto &iter : actunit_nodes_info->second) {
      config_relus_.insert(iter.first);
    }
  }

  if (config_relus_.empty()) {
    config_relus_ = {kRelu, kRelu6, kLeakyRelu, kPRelu};
  }

  config_read_ = true;
  return true;
}

ge::graphStatus FixPipeReluQuantPass::Run(
    ge::GraphPtr &graph,
    ge::CustomPassContext &pass_context) {
  if (graph == nullptr) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // 读取配置
  if (!ReadConfig(pass_context)) {
    return ge::GRAPH_NOT_CHANGED;
  }

  std::vector<ge::GNode> all_nodes = graph->GetDirectNode();
  bool any_fusion = false;
  std::unordered_map<ge::GNodePtr, ge::GNodePtr> target_map;

  for (auto &node : all_nodes) {
    ge::AscendString node_type;
    if (node.GetType(node_type) != ge::GRAPH_SUCCESS) {
      continue;
    }

    std::string type_str(node_type.GetString());
    if (!IsSupportCubeType(type_str)) {
      continue;
    }

    ge::GNodePtr node_ptr = std::make_shared<ge::GNode>(node);

    ge::GNodePtr head_node = FixpipeComm::GetMergeNodeByCube(node_ptr);
    if (head_node == nullptr) {
      head_node = node_ptr;
    }

    // 对Cube节点做环检测（与FE一致）
    if (FixpipeComm::CheckEltwiseCycleExist(head_node)) {
      continue;
    }

    std::vector<MatchResult> match_results;
    if (!FindReluQuantPattern(head_node, match_results)) {
      continue;
    }

    for (const auto &match_result : match_results) {
      if (!CheckFusionCondition(match_result)) {
        continue;
      }

      ge::graphStatus status = DoFusion(graph, match_result, target_map);
      if (status == ge::GRAPH_SUCCESS) {
        any_fusion = true;
      }
    }
  }

  return any_fusion ? ge::GRAPH_SUCCESS : ge::GRAPH_NOT_CHANGED;
}

REG_FUSION_PASS(FixPipeReluQuantPass).Stage(CustomPassStage::kCompatibleInherited);

}  // namespace fixpipe

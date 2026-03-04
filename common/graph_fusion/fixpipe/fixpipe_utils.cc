/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

#include "fixpipe/fixpipe_utils.h"
#include "fixpipe/fixpipe_common.h"
#include "fixpipe/fixpipe_addinputstrategy.h"
#include "fixpipe/fixpipe_platform_adapter.h"

#include "ge/ge_api.h"
#include "ge/ge_utils.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "common/inc/error_util.h"

#include <memory>
#include <sstream>
#include <vector>
#include <string>

namespace ge {
namespace fixpipe {

#define FIXPIPE_CHECK_NOTNULL(ptr) \
  do { \
    if ((ptr) == nullptr) { \
      OPS_LOG_E("Fixpipe", "Check not null failed: " #ptr); \
      return ge::FAILED; \
    } \
  } while (0)

#define FIXPIPE_CHECK(condition, error_action) \
  do { \
    if (!(condition)) { \
      OPS_LOG_E("Fixpipe", "Check failed: " #condition); \
      error_action; \
    } \
  } while (0)

namespace {
 ge::GNode* GetCubeNode(const std::stack<FixPipeNodeInfo> &cur_pass) {
  std::stack<FixPipeNodeInfo> tmp_pass(cur_pass);
  ge::GNode* node = nullptr;
  while (!tmp_pass.empty()) {
    node = tmp_pass.top().GetNode();
    tmp_pass.pop();
  }
  return node;
}

void GetPath(ge::GNode* &input_node, ge::GNode* &cube_node, int32_t &path_size) {
  int32_t max_depth = kEltMaxDepth;
  ge::GNode* cur_node = input_node;
  while (max_depth > 0) {
    if (cur_node == nullptr) {
      break;
    }
    if (cur_node == cube_node) {
      path_size++;
      break;
    }
    auto [in_node, port_idx] = cur_node.GetInDataNodesAndPortIndexs(0);
    if (in_node != nullptr) {
      cur_node = in_node;
    } else {
      break;
    }
    max_depth--;
  }
}

std::vector<std::string> FindNonSubstrings(const std::vector<std::string>& strings) {
  std::vector<std::string> result;
  for (const auto &str : strings) {
    bool is_substring = false;
    for (const auto &candidate : strings) {
      if (str == candidate) continue;
      if (candidate.find(str) != std::string::npos) {
        is_substring = true;
        break;
      }
    }
    if (!is_substring) {
      result.push_back(str);
      OPS_LOG_D("Fixpipe", "Add selected pass_hash = %s", str.c_str());
    }
  }
  return result;
}
} 

constexpr uint32_t FIXPIPE_INPUT_2_INDEX = 2;
constexpr uint32_t FIXPIPE_INPUT_3_INDEX = 3;
constexpr uint32_t FIXPIPE_INPUT_4_INDEX = 4;
constexpr uint32_t FIXPIPE_INPUT_5_INDEX = 5;
constexpr uint32_t FIXPIPE_INPUT_6_INDEX = 6;
constexpr uint32_t FIXPIPE_INPUT_7_INDEX = 7;
constexpr uint32_t FIXPIPE_INPUT_8_INDEX = 8;
constexpr uint32_t FIXPIPE_INPUT_9_INDEX = 9;
constexpr uint32_t ELTWISE_SUB_TYPE = 2;
constexpr uint32_t ELTWISE_ADD_TYPE = 1;
constexpr uint32_t INSERTWOINDEX = 2;
constexpr uint32_t NODECANTACCES = 2;
constexpr uint32_t ELTWISEOPSUBSTRINDEX = 3;
constexpr uint32_t TWOINPUTSIZE =  2U;
const std::string FIXPIPE_TMP_PRE_PASS_NODE = "_fixpipe_tmp_pre_pass_node";
const std::string kSameFixpipeNodeScope = "_fixpipe_scope";
constexpr uint32_t PROBE_DEPTH_MAX = 5;

bool FixpipeUtils::ReadConfig(const bool &skip_trans) {
  OPS_LOG_D("Fixpipe", "Begin to read config.");
  PlatFormInfos platform_infos;
  OptionalInfos optional_infos;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_infos, optional_infos) != SUCCESS) {
    OPS_LOG_W("Fixpipe", "Fail to get platform info without soc version.");
    return false;
  }
  std::vector<CONFIGDTYPE> cubeconfigtype;
  std::map<std::string, std::vector<CONFIGDTYPE>> cubmap;
  for (auto &iter : kSupportFixpipeCubeTypeVec) {
    cubmap.emplace(make_pair(iter, cubeconfigtype));
  }
  if (skip_trans) {
    cubmap.emplace(TRANSDATA, cubeconfigtype);
  }
  FixPipeUnit cube_ops(kCubeUnit, cubmap);
  m_idxtonodetypes_.push_back(cube_ops);
  unitmapindex_.emplace(make_pair(kCubeUnit, 0));
  uint32_t index = 1;
  std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> fixpipe_map;
  std::vector<std::string> unit_list;
  std::map<std::string, std::vector<std::string>> depends_units;
  FixpipeComm::ReadPlatFormConfig(skip_trans, unit_list, depends_units, fixpipe_map);
  if (unit_list.empty()) {
    return false;
  }
  for (auto &iter : unit_list) {
    FixPipeUnit unitops(iter, fixpipe_map[iter]);
    unitmapindex_.emplace(make_pair(iter, index));
    index++;
    OPS_LOG_D("Fixpipe", "unit name = %s", iter.c_str());
    for (auto &depends : depends_units[iter]) {
      OPS_LOG_D("Fixpipe", "depends = %s", depends.c_str());
    }
    unitops.SetDependUnits(depends_units[iter]);
    m_idxtonodetypes_.push_back(unitops);
  }
  for (auto &unit : m_idxtonodetypes_) {
    const std::vector<std::string> depend_unitsname = unit.GetDependsUnits();
    if (depend_unitsname.empty()) {
      continue;
    }
    std::vector<uint32_t> depend_unitindex;
    for (auto &unitname : depend_unitsname) {
      OPS_LOG_D("Fixpipe", "match unit name = %s index = [%u] GetName() = %s ", unit.GetName().c_str(), unitmapindex_[unitname],
              unitname.c_str());
      depend_unitindex.push_back(unitmapindex_[unitname]);
    }
    unit.SetDependUnitsIndex(depend_unitindex);
  }
  return true;
}

bool FixpipeUtils::IsConfictWithSkipConfig(const FixPipePassInfo &cur_pass, const uint32_t &ret_index) const {
  std::vector<uint32_t> cur_index;
  for (auto &index : cur_pass.m_opnodes) {
    OPS_LOG_D("Fixpipe", "cur_index = %u", index.GetBelongUnitIndex());
    cur_index.push_back(index.GetBelongUnitIndex());
  }
  return IsConfictWithSkipConfig(cur_index, ret_index);
}

bool FixpipeUtils::IsConfictWithSkipConfig(const std::vector<uint32_t> &index, const uint32_t &ret_index) const {
  std::vector<uint32_t> depend_indexs = m_idxtonodetypes_[ret_index].GetDependsUnitsIndex();
  OPS_LOG_D("Fixpipe", "ret_index = %u", ret_index);
  for (auto &depend_index : depend_indexs) {
    if (std::find(index.begin(), index.end(), depend_index) == index.end()) {
      OPS_LOG_D("Fixpipe", "depend_index isn't = %u", depend_index);
      return false;
    }
  }
  return true;
}

bool FixpipeUtils::IsConfictWithSkipConfig(std::stack<uint32_t> index, const uint32_t &ret_index) const {
  std::vector<uint32_t> cur_index;
  while (!index.empty()) {
    auto node = index.top();
    OPS_LOG_D("Fixpipe", "cur_index = %d", node);
    cur_index.push_back(static_cast<uint32_t>(node));
    index.pop();
  }
  return IsConfictWithSkipConfig(cur_index, ret_index);
}

bool FixpipeUtils::JudgeCachePass(const FixPipeNodeInfo &node, stack<uint32_t> &index, uint32_t &ret_index) const {
  uint32_t cur_index;
  OPS_LOG_D("Fixpipe", "JudgeCachePass start node name = %s type = %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str());
  if (index.empty()) {
    cur_index = 0;
  } else {
    cur_index = index.top();
  }
  OPS_LOG_D("Fixpipe", "JudgeCachePass  cur_index= %d", cur_index);
  bool find_flag = false;
  if (index.empty() && node.GetIsHeadNode() &&
      FixpipeComm::GetFixpipeCubeType(node.GetNode()) != FixpipeCubeType::NotCube) {
    ret_index = 0;
    OPS_LOG_D("Fixpipe", "JudgeCachePass is headcubenode node = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return true;
  }
  for (size_t i = cur_index + 1; i < m_idxtonodetypes_.size(); i++) {
    find_flag = GetNodeIndex(node, static_cast<uint32_t>(i));
    if (find_flag) {
      ret_index = i;
      break;
    }
  }
  if (!find_flag) {
    return false;
  }
  OPS_LOG_D("Fixpipe", "JudgeCachePass node can fixpipe name = %s type = %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str());
  return IsConfictWithSkipConfig(index, ret_index);
}

bool FixpipeUtils::GetNodeIndex(const FixPipeNodeInfo &node, const uint32_t &index) const {
  for (auto &nodetype : m_idxtonodetypes_[index].GetNode()) {
    std::string node_type;
    if (node.GetNode()->GetType() == ELTWISE) {
      node_type = GetEltWiseType(node);
    } else {
      node_type = node.GetNode()->GetType();
    }
    if (nodetype.first == node_type) {
      OPS_LOG_D("Fixpipe", "GetNodeIndex node is name = %s type = %s index= %u", node.GetNode()->GetName().c_str(),
              node.GetNode()->GetType().c_str(), index);
      return true;
    }
  }
  return false;
}

bool FixpipeUtils::PreCachePass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const {
  std::vector<ge::GNode*> fixpipe_nodes;
  for (const auto &item : cur_pass.m_opnodes) {
    fixpipe_nodes.emplace_back(item.GetNode());
  }
  fixpipe_nodes.emplace_back(node.GetNode());
  std::vector<std::vector<ge::GNode*>> cycle_nodes;
  cycle_nodes.emplace_back(fixpipe_nodes);
  if (cycle_detector_->HasDetectedCycle(cycle_nodes)) {
    return false;
  }
  if (FiltrNodeStrategy(node) != SUCCESS) {
    return false;
  }
  if (!FixpipeComm::CheckIsInVector(cur_pass.m_opnodes)) {
    return false;
  }
  Status ret = FiltrNodeStrategyForQuant(node, cur_pass.m_opnodes[cur_pass.m_opnodes.size() - 1]);
  if (ret != SUCCESS) {
    OPS_LOG_D("Fixpipe", "PreCachePass post relu+quant node can't be fixpipe name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  bool find_flag = false;
  uint32_t ret_index = 0;
  if (!cur_pass.m_opnodes.empty()) {
    for (uint32_t i = cur_pass.unit_index + 1; i < static_cast<uint32_t>(m_idxtonodetypes_.size()); i++) {
      find_flag = GetNodeIndex(node, i);
      if (find_flag) {
        ret_index = i;
        break;
      }
    }
  }
  if (!find_flag) {
    return false;
  }
  return IsConfictWithSkipConfig(cur_pass, ret_index);
}

bool FixpipeUtils::PreMatchAcorrdingToPass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const {
  bool not_support_fixpipe_node = false;
  node.GetNode().GetAttr(kNotSupportFixpipeFusion, not_support_fixpipe_node);
  if (not_support_fixpipe_node) {
    return false;
  }
  if (!IsInWhitelist(node)) {
    OPS_LOG_D("Fixpipe", "node isn't IsInWhitelist name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  if (!node.GetIsHeadNode() && FixpipeComm::GetFixpipeCubeType(node.GetNode()) != FixpipeCubeType::NotCube) {
    OPS_LOG_D("Fixpipe", "node isnt headcube name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  if (!PreCachePass(cur_pass, node)) {
    OPS_LOG_D("Fixpipe", "node isn't PreCachePass name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  OPS_LOG_D("Fixpipe", "node isn' name = %s type = %s", node.GetNode()->GetName().c_str(), node.GetNode()->GetType().c_str());
  return true;
}

bool FixpipeUtils::NeedToCutPass(FixPipePassInfo &m_pass) const {
  if (m_pass.m_opnodes.size() == 1) {
    OPS_LOG_D("Fixpipe", "only has headnode");
    return true;
  }
  FixPipeNodeInfo node = m_pass.m_opnodes[m_pass.m_opnodes.size() - 1];
  auto out_nodes = node.GetNode().GetOutDataNodesAndPortIndexs(0);
  if (out_nodes.empty()) {
    OPS_LOG_D("Fixpipe", "GetOutDataNodes.empty");
    m_pass.m_flag = 2;  
    return false;
  }
  std::string cube_type = GetMergeInputNodeType(m_pass.m_opnodes[0].GetNode());
  auto head_out_nodes = m_pass.m_opnodes[0].GetNode().GetOutDataNodesAndPortIndexs(0);
  if (cube_type == kConv2DTransposeD && head_out_nodes.size() > 1) {
    if (m_pass.m_opnodes[1].GetNode()->GetType() == kAscendQuant ||
        m_pass.m_opnodes[1].GetNode()->GetType() == kAscendDequant) {
      OPS_LOG_D("Fixpipe", "Headnode is kConv2DTransposeD and second node is kAscendQuant or kAscendDequant, dont need to cut");
      m_pass.m_flag = 2;
      return false;
    }
    if (m_pass.m_opnodes[1].GetNode()->GetType() != kAscendQuant  &&
        m_pass.m_opnodes[1].GetNode()->GetType() != kAscendDequant) {
      OPS_LOG_D("Fixpipe", "Headnode is kConv2DTransposeD but second node is not kAscendQuant or kAscendDequant, need to cut");
      m_pass.m_flag = 1;
      return true;
    }
  }
  if (cube_type != CONV2D && out_nodes.size() > 1) {
    m_pass.m_flag = 2;  
    return false;
  }
  for (auto &[out_node, port_idx] : out_nodes) {
    FixPipeNodeInfo grandnode(out_node);
    if (!PreMatchAcorrdingToPass(m_pass, grandnode)) {
      OPS_LOG_D("Fixpipe", "Has a can't fixpipe outputnode name = %s type = %s", grandnode.GetNode()->GetName().c_str(),
              grandnode.GetNode()->GetType().c_str());
      m_pass.m_flag = 2;  
      return false;
    }
  }
  OPS_LOG_D("Fixpipe", " needto cut, passid = %d", m_pass.pass_index);
  m_pass.m_flag = 1;  
  return true;
}

std::string FixpipeUtils::GetEltWiseType(const FixPipeNodeInfo &node) const {
  uint32_t real_eltwisetype = 0;
  if (node.GetNode().GetAttr(kAttrEltwiseMode, real_eltwisetype)) {
    if (real_eltwisetype == ELTWISE_ADD_TYPE) {
      return kAdd;
    }
    if (real_eltwisetype == ELTWISE_SUB_TYPE) {
      return kSub;
    }
  }
  return ELTWISE;
}

bool FixpipeUtils::IsInWhitelist(const FixPipeNodeInfo &node) const {
  for (auto &unit : m_idxtonodetypes_) {
    for (auto &nodes : unit.GetNode()) {
      std::string node_type;
      if (node.GetNode()->GetType() == ELTWISE) {
        node_type = GetEltWiseType(node);
      } else {
        node_type = node.GetNode()->GetType();
      }
      if (nodes.first == node_type) {
        OPS_LOG_D("Fixpipe", "Node isinwhitelist name = %s type = %s", node.GetNode()->GetName().c_str(), node_type.c_str());
        return true;
      }
    }
  }
  return false;
}

template <typename... Args>
void FixpipeUtils::PrintNodeFilterReason(const FixPipeNodeInfo &node, const Args &...args) const {
  std::stringstream ss;
  (void)std::initializer_list<int>{(ss << args, 0)...};
  ss.flush();
  OPS_LOG_D("Fixpipe", "node[%s:%s] in fixpipe pass filter by %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str(), ss.str().c_str());
}

Status FixpipeUtils::FiltrNodeStrategy(const FixPipeNodeInfo &node) const {
  bool fake_cube = false;
  node.GetNode().GetAttr(kAttrFakeCubeNode, fake_cube);
  if (node.GetNode()->GetType() == TRANSDATA && !fake_cube) {
    return FiltrNodeStrategyForTransData(node);
  }
  if (node.GetNode()->GetType() == kAdd || node.GetNode()->GetType() == kSub || node.GetNode()->GetType() == ELTWISE) {
    return FiltrNodeStrategyForEltWise(node);
  }
  if (node.GetNode()->GetType() == kPRelu || node.GetNode()->GetType() == kLeakyRelu
     || node.GetNode()->GetType() == RELU6) {
    return FiltrNodeStrategyForRelu(node);
  }
  if (node.GetNode()->GetType() == CAST) {
    return FiltrNodeStrategyForCast(node);
  }
  return SUCCESS;
}

Status ge::fixpipe::FixpipeUtils::GetFixpipeNodeList(ge::GNode* conv_node) {
  ClearPasses();
  bool is_v350 = (PlatformAdapter::Instance().GetNpuArch() == NpuArch::DAV_3502);
  if (!ReadConfig(is_v350)) {
    return FAILED;
  }
  FIXPIPE_CHECK_NOTNULL(conv_node);
  FIXPIPE_CHECK_NOTNULL(conv_node->GetOpDesc());
  if (conv_node->GetType() == kMerge) {
    OPS_LOG_D("Fixpipe", "head node name = %s type = %s is merge not do with",
            conv_node->GetName().c_str(), conv_node->GetType().c_str());
    return FAILED;
  }
  if (FixpipeComm::CheckFixpipeAbilityAttr(conv_node->GetOpDesc(), FixpipeAbilityType::NodeCantAccess)) {
    OPS_LOG_D("Fixpipe", "Node[%s, %s] can not do fixpipe fusion.", conv_node->GetName().c_str(),
            conv_node->GetType().c_str());
    return FAILED;
  }
  ge::GNode* origin_conv_node = conv_node;
  OPS_LOG_D("Fixpipe", "convnode_name = %s type = %s", conv_node->GetName().c_str(), conv_node->GetType().c_str());
  ge::GNode* merge_node = FixpipeComm::GetMergeNodeByCube(conv_node);
  if (merge_node != nullptr) {
    conv_node = merge_node;
    OPS_LOG_D("Fixpipe", "head node has replaced with merge node name = %s type = %s", conv_node->GetName().c_str(),
          conv_node->GetType().c_str());
  }
  OPS_LOG_D("Fixpipe", "Fusion 2");
  auto cur_head_info = std::make_shared<FixPipeNodeInfo> (conv_node, origin_conv_node);
  cur_head_info->SetIsHeadNode(true);
  Graph* graph_ptr = conv_node->GetOwnerGraph();
  FIXPIPE_CHECK(graph_ptr == nullptr, OPS_LOG_E("Fixpipe", "Owner graph of cur node %s is null.", conv_node->GetName().c_str()); return FAILED);
  cycle_detector_ = GraphUtils::CreateSharedCycleDetector(graph_ptr);
  FIXPIPE_CHECK(cycle_detector_ == nullptr, OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][Fusion] cycle_detector_ is nullptr."); return FAILED);
  GenerateMatchedPasses(*cur_head_info);
  cur_head_info_ = cur_head_info;
  return SUCCESS;
}

Status ge::fixpipe::FixpipeUtils::SelectFixpipeNodeList(bool firstround_cut) {
  ModfiyMatchedPasses(firstround_cut);
  ClearOutputAnchorMap();
  for (auto &pass : m_matchpasses_) {
    OPS_LOG_D("Fixpipe", "Fusion 3 matchedpass passid = %d", pass.pass_index);
    for (auto &node : pass.m_opnodes) {
      OPS_LOG_D("Fixpipe", "Fusion 3 node_name = %s type = %s", node.GetNode()->GetName().c_str(),
              node.GetNode()->GetType().c_str());
      RecordOutputAnchorMap(node.GetNode());
    }
  }
  return SUCCESS;
}

Status ge::fixpipe::FixpipeUtils::CreateFixpipeNode(const string &pass_name, Graph &graph, std::vector<ge::GNode*> &new_nodes) {
  OPS_LOG_D("Fixpipe", "Fusion 4");
  if (InitInput() != SUCCESS) {
    OPS_LOG_W("Fixpipe", "The initialization of the fixpipe node construction strategy was not successful");
    return FAILED;
  }
  Status res = FusionImpl(pass_name, *cur_head_info_, graph, new_nodes);
  for (auto &node : not_support_fixpipe_fusion_nodes_) {
    auto op_desc = node->GetOpDesc();
    if (op_desc->HasAttr(kNotSupportFixpipeFusion)) {
      (void)node->GetOpDesc()->DelAttr(kNotSupportFixpipeFusion);
    }
  }
  return res;
}

Status FixpipeUtils::FiltrNodeStrategyForQuant(const FixPipeNodeInfo &cur_node, const FixPipeNodeInfo &prenode) const {
  if (cur_node.GetNode() != nullptr) {
    if (cur_node.GetNode()->GetType() != ASCEND_QUANT) {
      return SUCCESS;
    }
    if (IsDumpableOp(cur_node.GetNode()->GetOpDesc())) {
      OPS_LOG_D("Fixpipe", "Node[%s, %s] is dump able, can not be fused.",
              cur_node.GetNode()->GetNamePtr(), cur_node.GetNode()->GetTypePtr());
      return SUCCESS;
    }
    if (prenode.GetNode() == nullptr) {
      return SUCCESS;
    }
  }
  float scale = 0.0;
  cur_node.GetNode().GetAttr(ATTR_SCALE, scale);
  float offset = 0.0;
  cur_node.GetNode().GetAttr(ATTR_OFFSET, offset);
  if (scale < 0) {
    return FAILED;
  }
  if (prenode.GetNode()->GetType() == LEAKY_RELU_RELU) {
    float attr_negative_slope_a = 0.0;
    prenode.GetNode().GetAttr(ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
    if (attr_negative_slope_a < 0) {
      return FAILED;
    }
  }
  if (prenode.GetNode()->GetType() == kPRelu) {
    if (!FixpipeComm::CheckConstValueData(prenode.GetNode())) {
      return FAILED;
    }
  }
  if (prenode.GetNode()->GetType() == RELU6) {
    if (scale * kRelu6Value + offset < 0) {
      return FAILED;
    }
  }
  return SUCCESS;
}

Status FixpipeUtils::FiltrNodeStrategyForRelu(const FixPipeNodeInfo &node) const {
  if (node.GetNode()->GetOpDesc()->MutableInputDesc(0) == nullptr) {
    PrintNodeFilterReason(node, "input 0 is empty");
    return FAILED;
  }
  if (node.GetNode()->GetOpDesc()->MutableInputDesc(0)->GetDataType() == ge::DT_FLOAT16 ||
      node.GetNode()->GetOpDesc()->MutableInputDesc(0)->GetDataType() == ge::DT_INT8) {
    return SUCCESS;
  }
  PrintNodeFilterReason(node, "input data type is not fp16 or int8, cur input datatype is ",
      FixpipeComm::GetStrByDataTypeVec({node.GetNode()->GetOpDesc()->MutableInputDesc(0)->GetDataType()}));
  return FAILED;
}

Status FixpipeUtils::FiltrNodeStrategyForCast(const FixPipeNodeInfo &node) const {
  auto input_desc = node.GetNode()->GetOpDesc()->MutableInputDesc(0);
  auto output_desc = node.GetNode()->GetOpDesc()->MutableOutputDesc(0);
  if (input_desc == nullptr || output_desc == nullptr) {
    PrintNodeFilterReason(node, "input or output is null");
    return FAILED;
  }
  if (input_desc->GetDataType() != ge::DT_FLOAT) {
    PrintNodeFilterReason(node, "input dtype is not fp32, cur dtype is ",
                          FixpipeComm::GetStrByDataTypeVec({input_desc->GetDataType()}));
    return FAILED;
  }
  auto out_data_type = output_desc->GetDataType();
  if (out_data_type != ge::DT_BF16 && out_data_type != ge::DT_FLOAT16) {
    PrintNodeFilterReason(node, "output dtype is not bf16 or fp16, output dtype is ",
                          FixpipeComm::GetStrByDataTypeVec({out_data_type}));
    return FAILED;
  }
  if (node.GetCubeNode() != nullptr &&
      FixpipeComm::CheckFixpipeAbilityAttr(node.GetCubeNode()->GetOpDesc(), FixpipeAbilityType::UseGmAtomicAdd)) {
    PrintNodeFilterReason(node, "Cube node has using atomic write.");
    return FAILED;
  }
  return SUCCESS;
}

Status FixpipeUtils::FiltrNodeStrategyForTransData(const FixPipeNodeInfo &node) const {
  auto input_desc = node.GetNode()->GetOpDesc()->MutableInputDesc(0);
  if (input_desc == nullptr) {
    PrintNodeFilterReason(node, "input is empty");
    return FAILED;
  }
  auto output_desc = node.GetNode()->GetOpDesc()->MutableOutputDesc(0);
  if (output_desc == nullptr) {
    PrintNodeFilterReason(node, "output is empty");
    return FAILED;
  }
  auto input_format = static_cast<ge::Format>(ge::GetPrimaryFormat(input_desc->GetFormat()));
  auto output_format = static_cast<ge::Format>(ge::GetPrimaryFormat(output_desc->GetFormat()));
  if (input_format == ge::FORMAT_FRACTAL_NZ && output_format == ge::FORMAT_ND) {
    return SUCCESS;
  }
  if (input_format == ge::FORMAT_NC1HWC0 && output_format == ge::FORMAT_NHWC) {
    return SUCCESS;
  }
  if (input_format == ge::FORMAT_NDC1HWC0 && output_format == ge::FORMAT_NDHWC) {
    return SUCCESS;
  }
  PrintNodeFilterReason(node,
                        "only support input:output format is [FRACTAL_NZ:FORMAT_ND, NC1HWC0:NHWC, NDC1HWC0, NDHWC]");
  return FAILED;
}

Status FixpipeUtils::CheckEltWiseShapeIsSame(
    const FixPipeNodeInfo &node, const ge::GeTensorDescPtr &input_desc0, const ge::GeTensorDescPtr &input_desc1) const
{
  int64_t fixpipe_support_attr = 0UL;
  auto op_desc = node.GetNode()->GetOpDesc();
  op_desc->GetAttr(kSupportFixPipeAbility, fixpipe_support_attr);
  OPS_LOG_D("Fixpipe", "node %s support_fixpipe_ability is 0x%lx", node.GetNode()->GetNamePtr(), fixpipe_support_attr);
  if (FixpipeComm::CheckFixpipeAbilityAttr(node.GetNode()->GetOpDesc(),
                                           FixpipeAbilityType::SupportPostEltwiseBroadcast)) {
    return SUCCESS;
  }

  if (!(input_desc0->GetShape() == input_desc1->GetShape())) {
    PrintNodeFilterReason(node, "input1 or input2 shape is not same, ", "input0 is ",
                          input_desc0->GetShape().ToString(), "input1 is ", input_desc1->GetShape().ToString());
    return FAILED;
  }
  if (!(input_desc0->GetOriginShape() == input_desc1->GetOriginShape())) {
    PrintNodeFilterReason(node, "input1 or input2 origin shape is not same, ", "input0 is ",
                          input_desc0->GetOriginShape().ToString(), "input1 is ",
                          input_desc1->GetOriginShape().ToString());
    return FAILED;
  }

  return SUCCESS;
}

Status FixpipeUtils::FiltrNodeStrategyForEltWise(const FixPipeNodeInfo &node) const {
  if (node.GetNode().GetInputsSize() != TWOINPUTSIZE) {
    PrintNodeFilterReason(node, "input size is not 2");
    return FAILED;
  }
  auto input_desc0 = node.GetNode()->GetOpDesc()->MutableInputInputDesc(0);
  auto input_desc1 = node.GetNode()->GetOpDesc()->MutableInputInputDesc(1);
  if (input_desc0 == nullptr || input_desc1 == nullptr) {
    return FAILED;
  }
  if (input_desc0->GetFormat() != input_desc1->GetFormat()) {
    PrintNodeFilterReason(node, "input1 or input2 format is not same, ", "input0 is ",
                          static_cast<uint32_t>(input_desc0->GetFormat()), "input1 is ",
                          static_cast<uint32_t>(input_desc1->GetFormat()));
    return FAILED;
  }
  if (CheckEltWiseShapeIsSame(node, input_desc0, input_desc1) != SUCCESS) {
    return FAILED;
  }
  if ((input_desc0->GetDataType() != ge::DT_FLOAT16) || (input_desc1->GetDataType() != ge::DT_FLOAT16)) {
    PrintNodeFilterReason(node, "input1 or input2 data type is not fp16, ", "input0 is ",
                          FixpipeComm::GetStrByDataTypeVec({input_desc0->GetDataType()}), "input1 is ",
                          FixpipeComm::GetStrByDataTypeVec({input_desc1->GetDataType()}));
    return FAILED;
  }
  if (node.GetNode()->GetType() == kAdd) {
    return;
SUCCESS;
  } else if (node.GetNode()->GetType() == ELTWISE) {
    auto node_type = GetEltWiseType(node);
    if (node_type == kAdd || node_type == ELTWISE) {
      return SUCCESS;
    }
  }
  ge::GNode* cur_pass_pre_node = nullptr;
  node.GetNode().GetExtAttr(FIXPIPE_TMP_PRE_PASS_NODE, cur_pass_pre_node);
  if (cur_pass_pre_node == nullptr) {
    return SUCCESS;
  }
  if (FixpipeComm::CheckPeerOutNode(node.GetNode(), 1) != SUCCESS) {
    return FAILED;
  }
  auto [input1_node, port_idx] = node.GetNode().GetInDataNodesAndPortIndexs(1);
  if (input1_node == cur_pass_pre_node) {
    PrintNodeFilterReason(node, "input1 node is same wiht cur pass pre node, ", "input0 is ", input1_node->GetName(),
                          "cur pass pre node is ", cur_pass_pre_node->GetName());
    return FAILED;
  }
  return SUCCESS;
}

Status FixpipeUtils::JudgeIsMatch(const FixPipeNodeInfo &node, stack<uint32_t> &cur_index, uint32_t &ret_index) const {
  if (!IsInWhitelist(node)) {
    OPS_LOG_D("Fixpipe", "JudgeIsMatch node isn't inwhitelist name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return FAILED;
  }
  if (!node.GetIsHeadNode() && FixpipeComm::GetFixpipeCubeType(node.GetNode()) != FixpipeCubeType::NotCube) {
    OPS_LOG_D("Fixpipe", "JudgeIsMatch node iscube but node headnode name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return FAILED;
  }
  if (cur_index.size() > m_idxtonodetypes_.size()) {
    OPS_LOG_D("Fixpipe", "JudgeIsMatch cur_index size = %zu  m_idxtonodetypes_ size = %zu", cur_index.size(),
            m_idxtonodetypes_.size());
    return FAILED;
  }
  if (!cur_index.empty() && cur_index.top() >= static_cast<uint32_t>(m_idxtonodetypes_.size() - 1)) {
    OPS_LOG_D("Fixpipe", "JudgeIsMatch cur_index is last top = %u  m_idxtonodetypes_ size = %zu", cur_index.top(),
            m_idxtonodetypes_.size());
    return FAILED;
  }
  if (!JudgeCachePass(node, cur_index, ret_index)) {
    OPS_LOG_D("Fixpipe", "JudgeIsMatch node isnt JudgeCachePass name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return FAILED;
  }
  if (FiltrNodeStrategy(node) != SUCCESS) {
    return FAILED;
  }
  OPS_LOG_D("Fixpipe", "JudgeIsMatch node is true name = %s type = %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str());
  return SUCCESS;
}

void FixpipeUtils::GetFusionNodes(const std::stack<FixPipeNodeInfo> &cur_pass,
                                  std::vector<ge::GNode*> &fusion_nodes) const {
  std::stack<FixPipeNodeInfo> tmp_pass(cur_pass);
  while (!tmp_pass.empty()) {
    fusion_nodes.emplace_back(tmp_pass.top().GetNode());
    tmp_pass.pop();
  }
}

std::string FixpipeUtils::GetCubeType(const std::stack<FixPipeNodeInfo> &cur_pass) const {
  std::stack<FixPipeNodeInfo> tmp_pass(cur_pass);
  ge::GNode* node;
  while (!tmp_pass.empty()) {
    node = tmp_pass.top().GetNode();
    tmp_pass.pop();
  }
  return GetMergeInputNodeType(node);
}

std::string FixpipeUtils::GetMergeInputNodeType(const ge::GNode* &merge_node) const {
  auto merge_nodetype = merge_node->GetType();
  if (merge_nodetype != kMerge) {
    if (merge_nodetype == TRANSDATA) {
      auto [in_node, port_idx] = merge_node.GetInDataNodesAndPortIndexs(0);
      return in_node->GetType();
    } else {
      return merge_nodetype;
    }
  } else {
    for (size_t i = 0; i < merge_node.GetInputsSize(); i++) {
      auto [input_node, port_idx] = merge_node.GetInDataNodesAndPortIndexs(i);
      if (input_node != nullptr && input_node->GetType() == CONV2D) {
        return CONV2D;
      }
    }
    return merge_nodetype;
  }
}

void FixpipeUtils::GenerateMatchedPassesImpl(FixPipeNodeInfo &node,
                                              FixpipeMatchParams &fp_mch_params) {
  uint32_t tmp_cur_index = 0;
  const auto &fixpipe_node = node.GetNode();
  OPS_LOG_D("Fixpipe", "GenerateMatchedPassesImpl start node name = %s type = %s", fixpipe_node->GetName().c_str(),
          fixpipe_node->GetType().c_str());
  Status ret = JudgeIsMatch(node, fp_mch_params.cur_index, tmp_cur_index);
  if (ret != SUCCESS) {
    OPS_LOG_D("Fixpipe", "GenerateMatchedPassesImpl node can't be fixpipe name =%s type = %s", fixpipe_node->GetName().c_str(),
            fixpipe_node->GetType().c_str());
    return;
  }
  if (fp_mch_params.cur_index.size() > 1) {
    ret = FiltrNodeStrategyForQuant(node, fp_mch_params.cur_pass.top());
    if (ret != SUCCESS) {
      OPS_LOG_D("Fixpipe", "GenerateMatchedPassesImpl post relu+quant node can't be fixpipe name = %s type = %s",
              fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str());
());
      return;
    }
  }
  if (m_idxtonodetypes_[tmp_cur_index].GetName() == kPostEltwise) {
    ge::GNode* cube_node = GetCubeNode(fp_mch_params.cur_pass);
    int32_t path_size = 0;
    for (size_t i = 0; i < fixpipe_node.GetInputsSize(); i++) {
      auto [input_node, port_idx] = fixpipe_node.GetInDataNodesAndPortIndexs(i);
      GetPath(input_node, cube_node, path_size);
    }
    if (path_size > 1) {
      fixpipe_node.SetAttr(kNotSupportFixpipeFusion, true);
      OPS_LOG_D("Fixpipe", "GenerateMatchedPassesImpl node(%s) attr(not_support_fixpipe_fusion) is true.",
              fixpipe_node->GetName().c_str());
      not_support_fixpipe_fusion_nodes_.emplace_back(fixpipe_node);
      return;
    }
  }
  std::vector<ge::GNode*> fusion_nodes;
  GetFusionNodes(fp_mch_params.cur_pass, fusion_nodes);
  fusion_nodes.emplace_back(fixpipe_node);

  std::vector<std::vector<ge::GNode*>> cycle_nodes;
  cycle_nodes.emplace_back(fusion_nodes);
  if (cycle_detector_->HasDetectedCycle(cycle_nodes)) {
    node.SetNodeFixpipeability(NODECANTACCES);
    return;
  }
  node.SetNodeFixpipeability(1);
  node.SetBelongUnitType(m_idxtonodetypes_[tmp_cur_index].GetName());
  node.SetBelongUnitIndex(tmp_cur_index);
  fp_mch_params.cur_pass.push(node);
  fp_mch_params.cur_index.push(tmp_cur_index);
  OPS_LOG_D("Fixpipe", "GenerateMatchedPassesImpl node can fixpipe name = %s type = %s belong_unitname = %s index = %d",
          fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str(), node.GetBelongUnitType().c_str(),
          tmp_cur_index);

  GenerateMatchedPassesFromStack(fp_mch_params.cur_pass, fp_mch_params.fixpipe_index++, tmp)cur_index);
  auto out_nodes = fixpipe_node.GetOutDataNodesAndPortIndexs(0);
  if (out_nodes.size() > 1) {
    if (!FixpipeComm::CheckFixpipeAbilityAttr(node.GetCubeNode()->GetOpDesc(),
                                              FixpipeAbilityType::SupportMultipleOutput)) {
      OPS_LOG_D("Fixpipe", "GenerateMatchedPassesImpl node does not support multiple output fixpipe name = %s type = %s",
              fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str());
      fp_mch_params.cur_index.pop();
      fp_mch_params.cur_pass.pop();
      return;
    }
  }
  for (auto &[out_node, port_idx] : out_nodes) {
    OPS_LOG_D("Fixpipe", "GenerateMatchedPassesImpl node outnode fixpipe name = %s type = %s", out_node->GetName().c_str(),
            out_node->GetType().c_str());
    fixpipe_node.SetExtAttr(FIXPIPE_TMP_PRE_PASS_NODE, fixpipe_node);
    FixPipeNodeInfo grandnode(out_node, node.GetCubeNode());
    GenerateMatchedPassesImpl(grandnode, fp_mch_params);
  }
  fp_mch_params.cur_index.pop();
  fp_mch_params.cur_pass.pop();
  return;
}

void FixpipeUtils::GenerateMatchedPassesFromStack(const stack<FixPipeNodeInfo> &cur_pass, const uint32_t &pass_index,
                                                 const uint32_t &cur_index) {
  std::stack<FixPipeNodeInfo> print_pass(cur_pass);
  FixPipePassInfo tmp_pass;
  tmp_pass.m_flag = 0;
  tmp_pass.pass_index = pass_index;
  tmp_pass.unit_index = cur_index;
  std::stack<FixPipeNodeInfo> res_pass;
  while (!print_pass.empty()) {
    auto node = print_pass.top();
    res_pass.push(node);
    print_pass.pop();
  }
  while (!res_pass.empty()) {
    auto node = res_pass.top();
    tmp_pass.m_opnodes.push_back(node);
    res_pass.pop();
  }
  ChangeOrInsertPass(tmp_pass);
  return;
}

Status FixpipeUtils::ModfiyMatchedPasses(bool firstround_cut) {
  OPS_LOG_D("Fixpipe", "Start");
  if (m_matchpasses_.empty()) {
    return FAILED;
  }
  std::vector<FixPipePassInfo> tmp_passes(m_matchpasses_);
  m_matchpasses_.clear();
  if (firstround_cut) {
    for (auto &tmp_pass : tmp_passes) {
      if (!NeedToCutPass(tmp_pass)) {
        OPS_LOG_D("Fixpipe", "ModfiyMatchedPasses pass dont needtocut id = %d", tmp_pass.pass_index);
        m_matchpasses_.push_back(tmp_pass);
      }
    }
  } else {
    std::map<std::string, FixPipePassInfo> tmp_pass_map;
    std::vector<std::string> tmp_pass_hash_vec;
    for (auto &tmp_pass : tmp_passes) {
      if (tmp_pass.m_opnodes.size() == 1) {
        OPS_LOG_D("Fixpipe", "Only has headnode, remove it");
        continue;
      }
      std::string pass_hash = "";
      for (auto &node : tmp_pass.m_opnodes) {
        std::string node_id = "[" + std::to_string(node.GetNode()->GetOpDesc()->GetId()) + "]";
        pass_hash += node_id;
      }
      tmp_pass_map[pass_hash] = tmp_pass;
      tmp_pass_hash_vec.push_back(pass_hash);
      OPS_LOG_D("Fixpipe", "Add pass_hash = %s", pass_hash.c_str());
    }
    auto selected_passes = FindNonSubstrings(tmp_pass_hash_vec);
    for (auto &selected_pass : selected_passes) {
      m_matchpasses_.push_back(tmp_pass_map[selected_pass]);
    }
  }
  ModfiyMatchedPasseSecRound();
  return SUCCESS;
}

uint32_t FixpipeUtils::GetUnitIndex(const FixPipePassInfo &fixpipe_pass, const FixPipeNodeInfo &fixpipe_node) {
  uint32_t unit_index = 0;
  if (!fixpipe_pass.m_opnodes.empty()) {
    for (uint32_t i = fixpipe_pass.unit_index + 1; i < static_cast<uint32_t>(m_idxtonodetypes_.size()); i++) {
      bool find_flag = GetNodeIndex(fixpipe_node, i);
      if (find_flag) {
        unit_index = i;
        break;
      }
    }
  }
  return unit_index;
}

Status FixpipeUtils::ModfiyMatchedPasseSecRound() {
  OPS_LOG_D("Fixpipe", "Start sec round");
  if (m_matchpasses_.empty()) {
    return SUCCESS;
  }
  ge::GNode* cube_node = m_matchpasses_[0].m_opnodes[0].GetNode();
  std::string cube_type = GetMergeInputNodeType(cube_node);
  if (!FixpipeComm::CheckFixpipeAbilityAttr(cube_node->GetOpDesc(), FixpipeAbilityType::SupportMultipleOutput) &&
      m_matchpasses_.size() <= kFixpipeNodeLimited) {
    return SUCCESS;
  } else if (m_matchpasses_.size() == 1) {
    return SUCCESS;
  }
  int32_t min_length = kMaxDepth;
  for (auto &pass : m_matchpasses_) {
    min_length = std::min(min_length, static_cast<int32_t>(pass.m_opnodes.size()));
  }
  std::unordered_set<ge::GNode*> fixpipe_nodes;
  std::map<ge::GNode*, FixPipeNodeInfo> fixpipe_info;
  for (auto &pass : m_matchpasses_) {
    auto pass_nodes = pass.m_opnodes;
    for (auto &pass_node : pass_nodes) {
      fixpipe_nodes.emplace(pass_node.GetNode());
      fixpipe_info[pass_node.GetNode()] = pass_node;
    }
  }

  std::vector<ge::GNode*> out_nodes;
  bool cube_not_fixpipe_out_flag = false;
  auto cube_out_nodes = cube_node.GetOutDataNodesAndPortIndexs(0);
  for (auto &[node, port_idx] : cube_out_nodes) {
    if (fixpipe_nodes.count(node) != 0) {
      out_nodes.emplace_back(node);
    } else {
      cube_not_fixpipe_out_flag = true;
    }
  }
  std::vector<std::vector<ge::GNode*>> matched_pass;
  ge::GNode* branch_node = nullptr;
  if (out_nodes.size() > 1) {
    branch_node = cube_node;
  } else {
    for (int32_t i = 1; i < min_length; i++) {
      auto out_nodes_i = m_matchpasses_[0].m_opnodes[i].GetNode().GetOutDataNodesAndPortIndexs(0);
      if (out_nodes_i.size() > 1) {
        branch_node = m_matchpasses_[0].m_opnodes[i].GetNode();
        break;
      }
    }
  }
  if (branch_node == nullptr) {
    return SUCCESS;
  }
  if (cube_not_fixpipe_out_flag) {
    GenerateSinglePass(cube_node, matched_pass, fixpipe_nodes);
  } else {
    GeneratePass(cube_node, branch_node, matched_pass, fixpipe_nodes);
  }
  GenerateFixpipePasses(matched_pass, fixpipe_info);
  return SUCCESS;
}

void FixpipeUtils::GenerateSinglePass(ge::GNode* &cube_node,
                                     std::vector<std::vector<ge::GNode*>> &matched_pass,
                                     std::unordered_set<ge::GNode*> &fixpipe_nodes) const {
  ge::GNode* cur_node;
  std::vector<ge::GNode*> pass;
  pass.emplace_back(cube_node);
  auto cube_out_nodes = cube_node.GetOutDataNodesAndPortIndexs(0);
  for (auto &[node, port_idx] : cube_out_nodes) {
    if (!matched_pass.empty()) {
      return;
    }
    if (fixpipe_nodes.count(node) > 0) {
      matched_pass.push_back(pass);
      cur_node = node;
      while (fixpipe_nodes.count(cur_node) > 0) {
        matched_pass.back().emplace_back(cur_node);
        if (cur_node.GetOutputsSize() != 1) {
          break;
        }
        auto [next_node, next_port] = cur_node.GetOutDataNodesAndPortIndexs(0);
        cur_node = next_node;
      }
    }
  }
}

void FixpipeUtils::GeneratePass(ge::GNode* &cube_node, ge::GNode* &branch_node,
                              std::vector<std::vector<ge::GNode*>> &matched_pass,
                              std::unordered_set<ge::GNode*> &fixpipe_nodes) const {
  ge::GNode* cur_node = cube_node;
  std::vector<ge::GNode*> pass;
  while (cur_node != branch_node) {
    pass.emplace_back(cur_node);
    auto [next_node, port_idx] = cur_node.GetOutDataNodesAndPortIndexs(0);
    cur_node = next_node;
  }
  pass.emplace_back(branch_node);
  size_t count = 0;
  if (branch_node.GetOutputsSize() > static_cast<uint32_t>(kFixpipeNodeLimited)) {
    matched_pass.push_back(pass);
    count++;
  }
  auto branch_out_nodes = branch_node.GetOutDataNodesAndPortIndexs(0);
  for (auto &[node, port_idx] : branch_out_nodes) {
    if (count >= kFixpipeNodeLimited) {
      return;
    }
    if (fixpipe_nodes.count(node) > 0) {
      matched_pass.push_back(pass);
      count++;
      cur_node = node;
      while (fixpipe_nodes.count(cur_node) > 0) {
        matched_pass.back().emplace_back(cur_node);
        if (cur_node.GetOutputsSize() != 1) {
          break;
        }
        auto [next_node, next_port] = cur_node->GetOutDataNodesAndPortIndexs(0);
        cur_node = next_node;
      }
    }
  }
  if (matched_pass.size() < kFixpipeNodeLimited) {
    matched_pass.push_back(pass);
  }
}

void FixpipeUtils::GenerateFixpipePasses(std::vector<std::vector<ge::GNode*>> &matched_pass,
                                        std::map<ge::GNode*, FixPipeNodeInfo> &fixpipe_info) {
  m_matchpasses_.clear();
  uint32_t index_count = 0;
  for (auto &pass : matched_pass) {
    if (pass.size() < kPassMinSize) {
      continue;
    }
    FixPipePassInfo fixpipe_pass;
    fixpipe_pass.m_flag = kPassFlag;
    fixpipe_pass.unit_index = 0;
    fixpipe_pass.pass_index = index_count;
    for (auto &node : pass) {
      auto fixpipe_node = fixpipe_info[node];
      uint32_t unit_index = GetUnitIndex(fixpipe_pass, fixpipe_node);
      fixpipe_pass.m_opnodes.emplace_back(fixpipe_node);
      fixpipe_pass.unit_index = unit_index;
    }
    index_count++;
    m_matchpasses_.emplace_back(fixpipe_pass);
  }
}

void FixpipeUtils::ChangeOrInsertPass(FixPipePassInfo &tmp_pass) {
  bool find_flag = false;
  for (auto &m_already_pass : m_matchpasses_) {
    if (m_already_pass.m_opnodes.size() != tmp_pass.m_opnodes.size()) {
      continue;
    }
    bool m_find_flag = true;
    for (uint32_t index = 0; index < static_cast<uint32_t>(m_already_pass.m_opnodes.size()); index++) {
      if (m_already_pass.m_opnodes[index].GetNode()->GetName() != tmp_pass.m_opnodes[index].GetNode()->GetName()) {
        m_find_flag = false;
        OPS_LOG_D("Fixpipe", "ChangeOrInsertPass false index= %d", index);
        break;
      }
    }
    if (m_find_flag) {
      OPS_LOG_D("Fixpipe", "ChangeOrInsertPass find_flag = true");
      find_flag = true;
      break;
    }
  }
  if (!find_flag) {
    m_matchpasses_.push_back(tmp_pass);
  }
}

Status FixpipeUtils::GenerateMatchedPasses(FixPipeNodeInfo &conv_node) {
  if (!m_matchpasses_.empty()) {
    OPS_LOG_I("Fixpipe", "GenerateMatchedPasses WARNNIGN passes already exist.");
  }
  FixpipeMatchParams fp_mch_params;
  GenerateMatchedPassesImpl(conv_node, fp_mch_params);
  return SUCCESS;
}

Status FixpipeUtils::RelinkHeadEdges(FixPipeNodeInfo &head_node, FixPipeNodeInfo &fixpipeenhancenode) const {
  if (head_node.GetNode()->GetOutDataAnchor(0) == nullptr) {
    OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][RelinkHeadEdges] head_node[%s] outdataanchor empty.",
              head_node.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (fixpipeenhancenode.GetNode()->GetInDataAnchor(0) == nullptr) {
    OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][RelinkHeadEdges] fixpipenode [%s] indataanchor empty.",
              fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (ge::GraphUtils::AddEdge(head_node.GetNode()->GetOutDataAnchor(0),
                              fixpipeenhancenode.GetNode()->GetInDataAnchor(0)) != ge::GRAPH_SUCCESS) {
    OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][RelinkHeadEdges] Fail to add edge between src node [%s] and dst node[%s].",
              head_node.GetNode()->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (head_node.GetNode()->GetOpDesc()->MutableOutputDesc(0) != nullptr) {
    fixpipeenhancenode.GetNode()->GetOpDesc()->UpdateInputDesc(
        0, head_node.GetNode()->GetOpDesc()->MutableOutputDesc(0)->Clone());
  }
  return SUCCESS;
}

Status FixpipeUtils::RelinkOutputEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) const {
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes)) {
    return FAILED;
  }
  FixPipeNodeInfo last_tofuzednode = match_pass.m_opnodes[match_pass.m_opnodes.size() - 1];
  auto out_nodes_dataanchor = last_tofuzednode.GetNode()->GetOutDataAnchor(0);
  size_t out_data_size_num = last_tofuzednode.GetNode().GetOutputsSize();
  OPS_LOG_D("Fixpipe", "RelinkOpEdges 4 size = %zu", out_data_size_num);
  if (out_nodes_dataanchor == nullptr) {
    return SUCCESS;
  }
  for (auto &outnodes_peeranchor : out_nodes_dataanchor->GetPeerInDataAnchors()) {
    if (outnodes_peeranchor == nullptr) {
      continue;
    }
    auto outchild_node = outnodes_peeranchor->GetOwnerNode();
    FixPipeNodeInfo grandnode(outchild_node);
    outnodes_peeranchor->UnlinkAll();
    if (!FixpipeComm::AddEdges(fixpipeenhancenode.GetNode()->GetOutDataAnchor(0), outnodes_peeranchor,
                  fixpipeenhancenode.GetNode(), outchild_node)) {
      return FAILED;
    } else {
      OPS_LOG_D("Fixpipe", "src_node = %s dst_node = %s", fixpipeenhancenode.GetNode()->GetName().c_str(),
              outchild_node->GetName().c_str());
    }
    (void)FixpipeComm::RemoveAnchor(out_nodes_dataanchor, outnodes_peeranchor);
    (void)FixpipeComm::RemoveAnchor(last_tofuzednode.GetNode()->GetOutControlAnchor(), outchild_node->GetInControlAnchor());
  }
  return SUCCESS;
}

Status FixpipeUtils::RelinkAntiEltWiseEdges(ge::GNode* inputfather_node, const FixPipeNodeInfo &tofuzednode,
                                           FixPipeNodeInfo &fixpipeenhancenode) {
  FixPipeNodePair nodepair(inputfather_node, tofuzednode.GetNode());
  m_toantiquantnodes_.emplace(inputfather_node);
  if (inputfather_node->GetInDataAnchor(0) != nullptr &&
      inputfather_node->GetInDataAnchor(0)->GetPeerOutAnchor() != nullptr &&
      fixpipeenhancenode.GetNode()->GetInDataAnchor(1) != nullptr) {
    if (ge::GraphUtils::AddEdge(inputfather_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                fixpipeenhancenode.GetNode()->GetInDataAnchor(1)) != ge::GRAPH_SUCCESS) {
      OPS_LOG_E("Fixpipe",
          "[GraphOpt][FixpipePss][RelinkAntiEltWiseEdges]  Fail to add  edge between src node [%s] and dst node[%s].",
          inputfather_node->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
      return FAILED;
    }
  }
  if (inputfather_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetOpDesc()->MutableOutputDesc(0) !=
nullptr) {
    fixpipeenhancenode.GetNode()->GetOpDesc()->UpdateInputDesc(1, inputfather_node->GetInDataAnchor(0)
                                                                      ->GetPeerOutAnchor()
                                                                      ->GetOwnerNode()
                                                                      ->GetOpDesc()
                                                                      ->MutableOutputDesc(0)
                                                                      ->Clone());
  }
  return SUCCESS;
}

Status FixpipeUtils::RelinkOtherEltWiseEdges(ge::OutDataAnchorPtr peer_anchor, const FixPipeNodeInfo &tofuzednode,
                                              FixPipeNodeInfo &fixpipeenhancenode, ge::GNode* inputfather_node) const {
  if (peer_anchor != nullptr && fixpipeenhancenode.GetNode()->GetInDataAnchor(1) != nullptr) {
    if (ge::GraphUtils::AddEdge(peer_anchor, fixpipeenhancenode.GetNode()->GetInDataAnchor(1)) != ge::GRAPH_SUCCESS) {
      OPS_LOG_E("Fixpipe",
          "[GraphOpt][FixpipePss][RelinkOtherEltWiseEdges] Fail to add  edge between src node [%s] and dst node[%s].",
          inputfather_node->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
      return FAILED;
    }
  }
  if (fixpipeenhancenode.GetNode()->GetInControlAnchor() != nullptr &&
      FixpipeComm::HasEdge(inputfather_node->GetOutControlAnchor(), tofuzednode.GetNode()->GetInControlAnchor())) {
    if (ge::GraphUtils::AddEdge(inputfather_node->GetOutControlAnchor(),
                                fixpipeenhancenode.GetNode()->GetInControlAnchor()) != ge::GRAPH_SUCCESS) {
      OPS_LOG_E("Fixpipe",
          "[GraphOpt][FixpipePss][RelinkOtherEltWiseEdges] Fail to add  edge between src node [%s] and dst node[%s].",
          inputfather_node->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
      return FAILED;
    }
  }
  if (inputfather_node->GetOpDesc()->MutableOutputDesc(0) != nullptr) {
    fixpipeenhancenode.GetNode()->GetOpDesc()->UpdateInputDesc(
        1, inputfather_node->GetOpDesc()->MutableOutputDesc(0)->Clone());
  }
  return SUCCESS;
}

Status FixpipeUtils::RelinkEltWiseEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) {
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  OPS_LOG_D("Fixpipe", "RelinkOpEdges 3");
  for (auto &tofuzednode : fixednodeids) {
    if (tofuzednode.GetBelongUnitType() == kPostEltwise) {
      return RelinkEltWiseEdgesImpl(match_pass, tofuzednode, fixpipeenhancenode);
    }
  }
  return SUCCESS;
}

Status FixpipeUtils::RelinkEltWiseEdgesImpl(const FixPipePassInfo &match_pass, FixPipeNodeInfo &tofuzednode,
                                           FixPipeNodeInfo &fixpipeenhancenode) {
  OPS_LOG_D("Fixpipe", "RelinkOpEdges 3.1");
  for (auto &in_nodes_dataanchor : tofuzednode.GetNode()->GetAllInDataAnchors()) {
    if (in_nodes_dataanchor == nullptr) {
      OPS_LOG_D("Fixpipe", "in_nodes_dataanchor == null");
      continue;
    }
    auto peer_anchor = in_nodes_dataanchor->GetPeerOutAnchor();
    if (peer_anchor == nullptr) {
      OPS_LOG_D("Fixpipe", "peer_outanchor == null");
      continue;
    }
    auto inputfather_node = peer_anchor->GetOwnerNode();
    if (IsNodeInPass(match_pass.m_opnodes, inputfather_node)) {
      OPS_LOG_D("Fixpipe", "inputfathernode is infixpipenode name = %s", inputfather_node->GetName().c_str());
      continue;
    }
    if (inputfather_node->GetType() == kAscendAntiQuant) {
      return RelinkAntiEltWiseEdges(inputfather_node, tofuzednode, fixpipeenhancenode);
    } else {
      return RelinkOtherEltWiseEdges(peer_anchor, tofuzednode, fixpipeenhancenode, inputfather_node);
    }
  }
  return SUCCESS;
}

Status FixpipeUtils::RelinkOpEdges(FixPipeNodeInfo &head_node,
                                  const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) {
  if (RelinkHeadEdges(head_node, fixpipeenhancenode) != SUCCESS) {
    OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][RelinkOpEdges]  Fail to add edge between head node [%s] and dst node[%s].",
              head_node.GetNode()->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (RelinkEltWiseEdges(match_pass, fixpipeenhancenode) != SUCCESS) {
    OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][RelinkOpEdges]  Fail to add edge between  dst node[%s].",
              fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (RelinkOutputEdges(match_pass, fixpipeenhancenode) != SUCCESS) {
    OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][RelinkOpEdges]  Fail to add edge between  dst node[%s].",
              fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

bool FixpipeUtils::IsNodeInPass(const std::vector<FixPipeNodeInfo> &fixednodeids, const ge::GNode* input_node) const {
  bool found = (fixednodeids.end() != std::find(fixednodeids.begin(), fixednodeids.end(), input_node));
  OPS_LOG_D("Fixpipe", "IsNodeInPass is %u name = %s type = %s", found, input_node->GetName().c_str(),
          input_node->GetType().c_str());
  return found;
}

Status FixpipeUtils::AddInputs(Graph &graph, const FixPipePassInfo &match_pass,
                              ge::GNode* fixpipenode, std::vector<ge::GNode*> &new_nodes) {
  for (uint32_t i = FIXPIPE_INPUT_2_INDEX; i < 10; i++) {
    FixPipeFunctionParamPtr funtcparam;
    funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, i);
    FixPipeAddInputPtr addinputptr = AddInputStrategy(match_pass, funtcparam);
    if (addinputptr != nullptr) {
      if (addinputptr->DoAddInput(graph, match_pass, funtcparam, new_nodes) != SUCCESS) {
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status FixpipeUtils::AddInputDesc(ge::OpDescPtr cur_new_fixpipeopdesc) const {
  ge::GeShape shape{};
  ge::GeTensorDesc fakedesc(shape, ge::FORMAT_RESERVED, ge::DT_UNDEFINED);
  cur_new_fixpipeopdesc->AddInputDesc("x1", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("x2", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("quant_scale_0", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("relu_weight_0", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("clip_value_0", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("quant_scale_1", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("relu_weight_1", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("clip_value_1", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("anti_quant_scale", fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc("anti_quant_offset", fakedesc);
  return SUCCESS;
}

ge::GNode* FixpipeUtils::CreateFixpipeNode(const FixPipePassInfo &match_pass, const FixPipeNodeInfo &head_node,
                                           Graph &graph) const {
  OPS_LOG_D("Fixpipe", "CreateFixpipeNode 1 ");
  bool need_judge = true;
  std::string op_name = head_node.GetNode()->GetOpDesc()->GetName() + "_pass." + std::to_string(match_pass.pass_index);
  ge::OpDescPtr fixpipenodedesc = std::make_shared<ge::OpDesc>(op_name, kFixPipe);
  FIXPIPE_CHECK(fixpipenodedesc == nullptr,
               OPS_LOG_E("Fixpipe", "[GraphOpt][Fixpipepas][CrtHostNd] Fail to make shared of host op desc."); return nullptr);
  OPS_LOG_D("Fixpipe", "CreateFixpipeNode 2 ");
  ge::OpDescUtilsEx::SetType(fixpipenodedesc, kFixPipe);
  fixpipenodedesc.SetAttr(kAttrNeedJudgeDtype, need_judge);
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  std::vector<std::string> fuzedoptypes;
  std::vector<std::string> activatefixpipeunits;
  std::string eltwiseops;
  for (auto &tofuzednode : fixednodeids) {
    fuzedoptypes.push_back(tofuzednode.GetNode()->GetType());
    activatefixpipeunits.push_back(tofuzednode.GetBelongUnitType());
    if (tofuzednode.GetBelongUnitType() == kPostEltwise) {
      if (tofuzednode.GetNode()->GetType() == ELTWISE) {
        eltwiseops = GetEltWiseType(tofuzednode);
      } else {
        eltwiseops = tofuzednode.GetNode()->GetType();
      }
    }
  }
  if (fixednodeids[0].GetNode()->GetType() == ASCEND_DEQUANT &&
      fixednodeids[0].GetNode().HasAttr(ATTR_OFFSET)) {
    if (fixednodeids.size() > 1 && fixednodeids[1].GetBelongUnitType() == kRreAct) {
      fuzedoptypes.insert(fuzedoptypes.cbegin() + INSERTWOINDEX, ASCEND_QUANT);
    } else {
      fuzedoptypes.insert(fuzedoptypes.cbegin() + 1, ASCEND_QUANT);
    }
  }
  StringUtils::ToUpperString(eltwiseops);
  fixpipenodedesc.SetAttr(kEltwiseMode, eltwiseops.substr(0, ELTWISEOPSUBSTRINDEX));
  fixpipenodedesc.SetAttr(kFusionOpList, fuzedoptypes);
  fixpipenodedesc.SetAttr(kUnitList, activatefixpipeunits);
  AddInputDesc(fixpipenodedesc);
  if (!FixpipeComm::CheckIsInVector(match_pass.m_opnodes)) {
    return nullptr;
  }
  FixPipeNodeInfo last_tofuzednode = match_pass.m_opnodes[match_pass.m_opnodes.size() - 1];
  fixpipenodedesc->AddOutputDesc("output", *(last_tofuzednode.GetNode()->GetOpDesc()->MutableOutputDesc(0)));
  OPS_LOG_D("Fixpipe", "CreateFixpipeNode node_name = %s.", op_name.c_str());

  ge::GNode* fixpipenode = graph.InsertNode(head_node.GetNode(), fixpipenodedesc);
  return fixpipenode;
}

Status FixpipeUtils::DeleteToFusedNodeEdge(Graph &graph, const FixPipePassInfo &match_pass,
                                          std::set<ge::GNode*> &todeletenode) const {
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  for (auto &tofuzednode : fixednodeids) {
    if (graph.FindNode(tofuzednode.GetNode()->GetName()) == nullptr) {
      continue;
    }
    OPS_LOG_D("Fixpipe", "DeleteToFusedNodeEdge 2 name = %s type = %s", tofuzednode.GetNode()->GetName().c_str(),
            tofuzednode.GetNode()->GetType().c_str());
    todeletenode.emplace(tofuzednode.GetNode());
  }
  return SUCCESS;
}

Status FixpipeUtils::DeleteNode(const std::set<ge::GNode*> &todeletenode) {
  for (auto &node : todeletenode) {
    (void)ge::GraphUtils::IsolateNode(node, {});
    (void)ge::GraphUtils::RemoveNodeWithoutRelink(node->GetOwnerGraph(), node);
  }
  for (auto &node : m_toantiquantnodes_) {
    if (node == nullptr) {
      continue;
    } else {
      (void)ge::GraphUtils::IsolateNode(node, {});
      (void)ge::GraphUtils::RemoveNodeWithoutRelink(node->GetOwnerGraph(), node);
    }
  }
  return SUCCESS;
}

void FixpipeUtils::UpdateCycleDetection(const ge::GNode* &fixpipe_node,
                                       const std::vector<ge::GNode*> &original_nodes) {
  if (original_nodes.empty()) {
    OPS_LOG_D("Fixpipe", "No need to update connection_matrix, no fusion nodes.");
    return;
  }
  cycle_detector_->ExpandAndUpdate(original_nodes, fixpipe_node->GetName());
  return;
}

Status FixpipeUtils::FusionImpl(const string &pass_name, FixPipeNodeInfo &head_node, Graph &graph,
                               std::vector<ge::GNode*> &new_nodes) {
  std::vector<ge::GNode*> fixpipe_nodes;
  for (auto &pass : m_matchpasses_) {
    GraphFixpipeUtil::OriginOpAttrsVec node_vec;
    std::vector<ge::GNode*> original_nodes;
    std::unordered_set<ge::GNode*> original_nodes_set;
    std::vector<ge::GNode*> fusion_node_vec;
    for (auto &node : pass.m_opnodes) {
      const auto &node_ptr = node.GetNode();
      const std::string &op_type = node_ptr->GetType();
      bool is_cube_op = std::find(kSupportFixpipeCubeTypeVec.begin(), kSupportFixpipeCubeTypeVec.end(), op_type) !=
          kSupportFixpipeCubeTypeVec.end();
      if (!is_cube_op) {
        fusion_node_vec.emplace_back(node_ptr);
      }
      if (op_type == CAST || op_type == TRANSDATA || is_cube_op) {
        continue;
      }
      original_nodes_set.emplace(node_ptr);
      node_vec.emplace_back();
      node_vec.back().emplace_back(node_ptr->GetName());
      node_vec.back().emplace_back(op_type);
    }
    OPS_LOG_D("Fixpipe", "FusionImpl 1.1");
    ge::GNode* fixpipenode = CreateFixpipeNode(pass, head_node, graph);
    FIXPIPE_CHECK_NOTNULL(fixpipenode);
    OPS_LOG_D("Fixpipe", "FusionImpl 1.2");
    FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
    OPS_LOG_D("Fixpipe", "FusionImpl 1.3");
    AddInputs(graph, pass, fixpipenode, new_nodes);
    OPS_LOG_D("Fixpipe", "FusionImpl 1.4");
    RelinkOpEdges(head_node, pass, fixpipeenhancenode);
    OPS_LOG_D("Fixpipe", "FusionImpl 1.5");
    std::vector<ge::GNode*> fusion_nodes;
    fusion_nodes.push_back(fixpipenode);
    original_nodes.assign(original_nodes_set.begin(), original_nodes_set.end());
    FIXPIPE_CHECK_NOTNULL(cycle_detector_);
    UpdateCycleDetection(fixpipenode, fusion_node_vec);
    OPS_LOG_D("Fixpipe", "FusionImpl 1.6");
    (void)SetDataDumpAttr(original_nodes, fusion_nodes);
    GraphFixpipeUtil::RecordOriginalOpAttrs(original_nodes, fixpipenode->GetOpDesc(), pass_name, node_vec);
    GraphFixpipeUtil::StoreAndUpdataOriginFusionPassName(fixpipenode->GetOpDesc(), original_nodes, pass_name);
    fixpipe_nodes.push_back(fixpipenode);
  }
  OPS_LOG_D("Fixpipe", "Fixpipe_nodes size is %zu.", fixpipe_nodes.size());
  std::set<ge::GNode*> todeletenode;
  for (auto &pass : m_matchpasses_) {
    DeleteToFusedNodeEdge(graph, pass, todeletenode);
  }
  DeleteNode(todeletenode);
  if (fixpipe_nodes.empty()) {
    return FAILED;
  }
  for (const auto &node : fixpipe_nodes) {
    SetFixpipeRealtiveNodeScopeId(node);
  }
  return SUCCESS;
}

Status FixpipeUtils::InitInput2() {
  bool is_v350 = (PlatformAdapter::Instance().GetNpuArch() == NpuArch::DAV_3502);
  if (!is_v350) {
    FixPipeAddInputPtr strategy21ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy21>());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendQuant, strategy21ptr));
    OPS_LOG_D("Fixpipe", "strategy21 name = %s", ("quant_scale_0:" + kAscendQuant).c_str());
    FixPipeAddInputPtr strategy22ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy22>());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendRequant, strategy22ptr));
    OPS_LOG_D("Fixpipe", "strategy22 name = %s", ("quant_scale_0:" + kAscendRequant).c_str());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant, strategy22ptr));
    OPS_LOG_D("Fixpipe", "strategy22 name = %s", ("quant_scale_0:" + kAscendDequant).c_str());
  } else {
    FixPipeAddInputPtr strategy23ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy23>());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant, strategy23ptr));
    OPS_LOG_D("Fixpipe", "Add strategy23 name = %s", ("quant_scale_0:" + kAscendDequant).c_str());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant + "_" + RELU, strategy23ptr));
    OPS_LOG_D("Fixpipe", "Add strategy23 name = %s", ("quant_scale_0:" + kAscendDequant + "_" + RELU).c_str());
    FixPipeAddInputPtr strategy24ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy24>());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant + "_" + kLeakyRelu, strategy24ptr));
    OPS_LOG_D("Fixpipe", "Add strategy24 name = %s", ("quant_scale_0:" + kAscendDequant + "_" + kLeakyRelu).c_str());

    FixPipeAddInputPtr strategy25ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy25>());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant + "_" + kPRelu, strategy25ptr));
    OPS_LOG_D("Fixpipe", "Add strategy25 name = %s", ("quant_scale_0:" + kAscendDequant + "_" + kPRelu).c_str());

    FixPipeAddInputPtr patternedequnt_lut_ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategyDequntLut>());
    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant + "_" + kTanh, pattern_dequant_lut_ptr));
    OPS_LOG_D("Fixpipe", "Add strategy for pattern [%s]", ("quant_scale_0:" + kAscendDequant + "_" + kTanh).c_str());

    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant + "_" + kElu, pattern_dequant_lut_ptr));
    OPS_LOG_D("Fixpipe", "Add strategy for pattern [%s]", ("quant_scale_0:" + kAscendDequant + "_" + kElu).c_str());

    m_opmaps_.emplace(make_pair("quant_scale_0:" + kAscendDequant + "_" + kSigmoid, pattern_dequant_lut_ptr));
    OPS_LOG_D("Fixpipe", "Add strategy for pattern [%s]", ("quant_scale_0:" + kAscendDequant + "_" + kSigmoid).c_str());
  }
  return SUCCESS;
}

Status FixpipeUtils::InitInput3() {
  bool is_v350 = (PlatformAdapter::Instance().GetNpuArch() == NpuArch::DAV_3502);
  if (is_v350) {
    OPS_LOG_D("Fixpipe", "There is no need to init strategy for input3 while soc version is [%s].",
            PlatformAdapter::Instance().GetSocVersion().c_str());
    return SUCCESS;
  }
  FixPipeAddInputPtr strategy31ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy31>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kAscendQuant + "_" + kPRelu, strategy31ptr));
  OPS_LOG_D("Fixpipe", "strategy31 name = %s", ("relu_weight_0:" + kAscendQuant + "_" + kPRelu).c_str());
  FixPipeAddInputPtr strategy32ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy32>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kAscendDequant + "_" + kPRelu, strategy32ptr));
  OPS_LOG_D("Fixpipe", "strategy32 name = %s", ("relu_weight_0:" + kAscendDequant + "_" + kPRelu).c_str());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kAscendRequant + "_" + kPRelu, strategy32ptr));
  OPS_LOG_D("Fixpipe", "strategy32 name = %s", ("relu_weight_0:" + kAscendRequant + "_" + kPRelu).c_str());
  FixPipeAddInputPtr strategy33ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy33>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kPRelu, strategy33ptr));
  OPS_LOG_D("Fixpipe", "strategy33 name = %s", ("relu_weight_0:" + kPRelu).c_str());
  FixPipeAddInputPtr strategy34ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy34>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kAscendQuant + "_" + kLeakyRelu, strategy34ptr));
  OPS_LOG_D("Fixpipe", "strategy34 name = %s", ("relu_weight_0:" + kAscendQuant + "_" + kLeakyRelu).c_str());
  FixPipeAddInputPtr strategy35ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy35>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kAscendDequant + "_" + kLeakyRelu, strategy35ptr));
  OPS_LOG_D("Fixpipe", "strategy35 name = %s", ("relu_weight_0:" + kAscendDequant + "_" + kLeakyRelu).c_str());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kAscendRequant + "_" + kLeakyRelu, strategy35ptr));
  OPS_LOG_D("Fixpipe", "strategy35 name = %s", ("relu_weight_0:" + kAscendRequant + "_" + kLeakyRelu).c_str());
  FixPipeAddInputPtr strategy36ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy36>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + kLeakyRelu, strategy36ptr));
  OPS_LOG_D("Fixpipe", "strategy36 name = %s", ("relu_weight_0:" + kLeakyRelu).c_str());
  FixPipeAddInputPtr strategy37ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy37>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + CAST + "_" + kPRelu, strategy37ptr));
  OPS_LOG_D("Fixpipe", "strategy37 name = %s", ("relu_weight_0:" + CAST + "_" + kPRelu).c_str());
  FixPipeAddInputPtr strategy38ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy38>());
  m_opmaps_.emplace(make_pair("relu_weight_0:" + CAST + "_" + kLeakyRelu, strategy38ptr));
  OPS_LOG_D("Fixpipe", "strategy38 name = %s", ("relu_weight_0:" + CAST + "_" + kLeakyRelu).c_str());
  return SUCCESS;
}

Status FixpipeUtils::InitInput4() {
  FixPipeAddInputPtr strategy41ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy41>());
  m_opmaps_.emplace(make_pair("clip_value_0:" + RELU6, strategy41ptr));
  OPS_LOG_D("Fixpipe", "strategy41 name = %s", ("clip_value_0:" + RELU6).c_str());
  FixPipeAddInputPtr strategy42ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy42>());
  m_opmaps_.emplace(make_pair("clip_value_0:" + kAscendQuant + "_" + RELU6, strategy42ptr));
  OPS_LOG_D("Fixpipe", "strategy42 name = %s", ("clip_value_0:" + kAscendQuant + "_" + RELU6).c_str());
  FixPipeAddInputPtr strategy43ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy43>());
  m_opmaps_.emplace(make_pair("clip_value_0:" + kAscendDequant + "_" + RELU6, strategy43ptr));
  OPS_LOG_D("Fixpipe", "strategy43 name = %s", ("clip_value_0:" + kAscendDequant + "_" + RELU6).c_str());
  m_opmaps_.emplace(make_pair("clip_value_0:" + kAscendRequant + "_" + RELU6, strategy43ptr));
  OPS_LOG_D("Fixpipe", "strategy43 name = %s", ("clip_value_0:" + kAscendRequant + "_" + RELU6).c_str());
  FixPipeAddInputPtr strategy44ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy44>());
  m_opmaps_.emplace(make_pair("clip_value_0:" + CAST + "_" + RELU6, strategy44ptr));
  OPS_LOG_D("Fixpipe", "strategy44 name = %s", ("clip_value_0:" + CAST + "_" + RELU6).c_str());
  return SUCCESS;
}

Status FixpipeUtils::InitInput5() {
  FixPipeAddInputPtr strategy5xptr;
  bool is_v350 = (PlatformAdapter::Instance().GetNpuArch() == NpuArch::DAV_3502);
  if (!is_v350) {
    strategy5xptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy51>());
  } else {
    strategy5xptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy52>());
  }
  m_opmaps_.emplace(make_pair("quant_scale_1:" + kAscendQuant, strategy5xptr));
  OPS_LOG_D("Fixpipe", "strategy5x name = %s", ("quant_scale_1:" + kAscendQuant).c_str());
  return SUCCESS;
}

Status FixpipeUtils::InitInput6() {
  FixPipeAddInputPtr strategy61ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy61>());
  m_opmaps_.emplace(make_pair("relu_weight_1:" + kPRelu + "_" + kAscendQuant, strategy61ptr));
  OPS_LOG_D("Fixpipe", "strategy61 name = %s", ("relu_weight_1:" + kPRelu + "_" + kAscendQuant).c_str());

  FixPipeAddInputPtr strategy62ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy62>());
  m_opmaps_.emplace(make_pair("relu_weight_1:" + kPRelu, strategy62ptr));
  OPS_LOG_D("Fixpipe", "strategy62 name = %s", ("relu_weight_1:" + kPRelu).c_str());

  FixPipeAddInputPtr strategy63ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy63>());
  m_opmaps_.emplace(make_pair("relu_weight_1:" + kLeakyRelu + "_" + kAscendQuant, strategy63ptr));
  OPS_LOG_D("Fixpipe", "strategy63 name = %s", ("relu_weight_1:" + kLeakyRelu + "_" + kAscendQuant).c_str());
  FixPipeAddInputPtr strategy64ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy64>());
  m_opmaps_.emplace(make_pair("relu_weight_1:" + kLeakyRelu, strategy64ptr));
  OPS_LOG_D("Fixpipe", "strategy64 name = %s", ("relu_weight_1:" + kLeakyRelu).c_str());
  return SUCCESS;
}

Status FixpipeUtils::InitInput7() {
  FixPipeAddInputPtr strategy71ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy71>());
  FixPipeAddInputPtr strategy72ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy72>());
  m_opmaps_.emplace(make_pair("clip_value_1:" + RELU6, strategy71ptr));
  OPS_LOG_D("Fixpipe", "strategy71 name = %s", ("clip_value_1:" + RELU6).c_str());
  m_opmaps_.emplace(make_pair("clip_value_1:" + RELU6 + "_" + kAscendQuant, strategy72ptr));
  OPS_LOG_D("Fixpipe", "strategy72 name = %s", ("clip_value_1:" + RELU6 + "_" + kAscendQuant).c_str());
  return SUCCESS;
}

Status FixpipeUtils::InitInput8() {
  FixPipeAddInputPtr strategy81ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy81>());
  m_opmaps_.emplace(make_pair("anti_quant_scale:" + kAscendAntiQuant, strategy81ptr));
  OPS_LOG_D("Fixpipe", "strategy81 name = %s", ("anti_quant_scale:" + kAscendAntiQuant).c_str());
  return SUCCESS;
}

Status FixpipeUtils::InitInput9() {
  FixPipeAddInputPtr strategy91ptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy91>());
  m_opmaps_.emplace(make_pair("anti_quant_offset:" + kAscendAntiQuant, strategy91ptr));
  OPS_LOG_D("Fixpipe", "strategy91 name = %s", ("anti_quant_offset:" + kAscendAntiQuant).c_str());
  return SUCCESS;
}

Status FixpipeUtils::InitInputDefault() {
  FixPipeAddInputPtr strategydefaultptr = std::make_shared<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategyDefault>());
  m_opmaps_.emplace(make_pair("DEFAULT", strategydefaultptr));
  OPS_LOG_D("Fixpipe", "strategydefault name = DEFAULT");
  return SUCCESS;
}

Status FixpipeUtils::InitInput() {
  if (InitInput2() != SUCCESS) {
    return FAILED;
  }
  if (InitInput3() != SUCCESS) {
    return FAILED;
  }
  if (InitInput4() != SUCCESS) {
    return FAILED;
  }
  if (InitInput5() != SUCCESS) {
    return FAILED;
  }
  if (InitInput6() != SUCCESS) {
    return FAILED;
  }
  if (InitInput7() != SUCCESS) {
    return FAILED;
  }
  if (InitInput8() != SUCCESS) {
    return FAILED;
  }
  if (InitInput9() != SUCCESS) {
    return FAILED;
  }
  if (InitInputDefault() != SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}

void FixpipeUtils::ClearPasses() {
  m_matchpasses_.clear();
  m_toantiquantnodes_.clear();
  m_idxtonodetypes_.clear();
  unitmapindex_.clear();
  not_support_fixpipe_fusion_nodes_.clear();
}

void FixpipeUtils::CollectSwitchMergeNodes(const ge::GNode* &cube_node,
                                         std::vector<ge::GNode*> &fixpipe_nodes) const {
  fixpipe_nodes.emplace_back(cube_node);
  if (cube_node->GetType() != kMerge) {
    return;
  }
  auto [input_node, port_idx] = cube_node.GetInDataNodesAndPortIndexs(0);
  if (input_node == nullptr) {
    return;
  }
  std::vector<ge::GNode*> switch_nodes;
  for (const auto &in_anchor : input_node->GetAllInDataAnchors()) {
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr || peer_out_anchor->GetOwnerNode() == nullptr) {
      continue;
    }
    const auto peer_node = peer_out_anchor->GetOwnerNode();
    if (peer_node->GetType() == SWITCH) {
      switch_nodes.emplace_back(peer_node);
    }
  }

  if (!switch_nodes.empty()) {
    for (size_t i = 0; i < cube_node.GetInputsSize(); i++) {
      auto [node, port] = cube_node.GetInDataNodesAndPortIndexs(i);
      fixpipe_nodes.emplace_back(node);
    }
    for (const auto &node : switch_nodes) {
      fixpipe_nodes.emplace_back(node);
    }
  }
  return;
}

void FixpipeUtils::CollectFixpipe(const ge::GNode* &cube_node, std::vector<ge::GNode*> &fixpipe_nodes) const {
  if (cube_node == nullptr) {
    return;
  }
  for (const auto &out_anchor : cube_node->GetAllOutDataAnchors()) {
    if (out_anchor == nullptr) {
      continue;
    }
    auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
    for (const auto &peer_in_anchor : peer_in_anchors) {
      if (peer_in_anchor == nullptr) {
        continue;
      }
      auto peer_node = peer_in_anchor->GetOwnerNode();
      if (peer_node == nullptr) {
        continue;
      }
      if (peer_node->GetType() == kFixPipe) {
        if (peer_in_anchor->GetIdx() == 0) {
          fixpipe_nodes.emplace_back(peer_node);
        }
      } else {
        continue;
      }
    }
  }
}

void FixpipeUtils::CommonCollectFixpipeRelativeNodes(const ge::GNode* &node,
                                                  std::vector<ge::GNode*> &fixpipe_nodes) const {
  auto [in_data_node, port_idx] = node.GetInDataNodesAndPortIndexs(0);
  if (in_data_node == nullptr) {
    return;
  }
  ge::GNode* cube_node = in_data_node;
  if (cube_node == nullptr) {
    return;
  }
  CollectSwitchMergeNodes(cube_node, fixpipe_nodes);
  CollectFixpipe(cube_node, fixpipe_nodes);
}

void FixpipeUtils::SetFixpipeRealtiveNodeScopeId(const ge::GNode* &node) const {
  if (node->GetType() != kFixPipe) {
    return;
  }
  int64_t fixpipe_scope_id = 0;
  node.GetAttr(kSameFixpipeNodeScope, fixpipe_scope_id);
  if (fixpipe_scope_id != 0) {
    return;
  }
  std::vector<ge::GNode*> fixpipe_nodes;
  CommonCollectFixpipeRelativeNodes(node, fixpipe_nodes);
  if (fixpipe_nodes.empty()) {
    return;
  }
  fixpipe_scope_id = GetFixpipeAtomicId();
  for (auto setnode : fixpipe_nodes) {
    if (setnode == nullptr || setnode->GetOpDesc() == nullptr) {
      continue;
    }
    setnode.SetAttr(kSameFixpipeNodeScope, fixpipe_scope_id);
  }
}

uint32_t FixpipeUtils::GetFixpipeAtomicId() const {
  static std::atomic<uint32_t> global_cmo_id(1);
  return global_cmo_id.fetch_add(1, std::memory_order_relaxed);
}

FixPipeAddInputPtr FixpipeUtils::AddInputStrategy(const FixPipePassInfo &match_pass,
                                                 FixPipeFunctionParamPtr funtcparam) {
  switch (funtcparam->GetParaIndex()) {
    case FIXPIPE_INPUT_2_INDEX:  
      return AddInput2Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_3_INDEX:  
      return AddInput3Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_4_INDEX:  
      return AddInput4Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_5_INDEX:  
      return AddInput5Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_6_INDEX:  
      return AddInput6Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_7_INDEX:  
      return AddInput7Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_8_INDEX:  
      return AddInput8Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_9_INDEX:  
      return AddInput9Strategy(match_pass, funtcparam);
    default:
      return nullptr;
  }
}

FixPipeAddInputPtr FixpipeUtils::AddInputSingleUnitStrategy(const FixPipePassInfo &match_pass,
                                                         FixPipeFunctionParamPtr funtcparam,
                                                         const std::string &first_unitname) {
  OPS_LOG_D("Fixpipe", "AddInputSingleUnitStrategy funtcparam->GetInputName = %s inputdex = %d first_unitname = %s",
          funtcparam->GetInputName().c_str(), funtcparam->GetParaIndex(), first_unitname.c_str());
  std::string strategy_key = "DEFAULT";
  for (size_t idx = 1; idx < match_pass.m_opnodes.size(); idx++) {
    auto tofuzednode = match_pass.m_opnodes[idx];
    if (tofuzednode.GetBelongUnitType() == first_unitname) {
      funtcparam->SetFirstIndex(idx);
      funtcparam->SetSecondIndex(idx);
      OPS_LOG_D("Fixpipe", "first_index = %d firstname = %s second_index = %d secondname = %s", funtcparam->GetFirstIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str(),
              funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" + tofuzednode.GetNode()->GetType();
      break;
    }
  }
  OPS_LOG_D("Fixpipe", "AddInputSingleUnitStrategy strategy key is [%s].", strategy_key.c_str());
  auto iter = m_opmaps_.find(strategy_key);
  if (iter != m_opmaps_.end()) {
    return iter->second;
  }
  OPS_LOG_D("Fixpipe", "AddInputSingleUnitStrategy default");
  return m_opmaps_["DEFAULT"];
}

FixPipeAddInputPtr FixpipeUtils::AddInputAntiStrategy(const FixPipePassInfo &match_pass,
                                                    FixPipeFunctionParamPtr funtcparam,
                                                    const std::string &first_unitname) {
  OPS_LOG_D("Fixpipe", "AddInputAntiStrategy funtcparam->GetInputName = %s inputdex = %d first_unitname = %s",
          funtcparam->GetInputName().c_str(), funtcparam->GetParaIndex(), first_unitname.c_str());
  for (size_t idx = 1; idx < match_pass.m_opnodes.size(); idx++) {
    auto tofuzednode = match_pass.m_opnodes[idx];
    if (tofuzednode.GetBelongUnitType() != first_unitname) {
      continue;
    }
    for (auto &in_nodes_dataanchor : tofuzednode.GetNode()->GetAllInDataAnchors()) {
      if (in_nodes_dataanchor == nullptr) {
        OPS_LOG_E("Fixpipe", "[GraphOpt][FixpipePss][AddInputAntiStrategy] node [%s] ",
                  tofuzednode.GetNode()->GetName().c_str());
        continue;
      }
      auto peer_anchor = in_nodes_dataanchor->GetPeerOutAnchor();
      if (peer_anchor == nullptr) {
        continue;
      }
      auto inputfather_node = peer_anchor->GetOwnerNode();
      if (IsNodeInPass(match_pass.m_opnodes, inputfather_node)) {
        continue;
      }
      if (inputfather_node->GetType() != kAscendAntiQuant) {
        continue;
      }
      float scale_tmp = 0.0;
      if (!inputfather_node.GetAttr(ATTR_SCALE, scale_tmp)) {
        OPS_LOG_W("Fixpipe", "Get scale attr of quant node[%s] failed!", inputfather_node->GetName().c_str());
        return m_opmaps_["DEFAULT"];
      }
      float offset_a = 0.0f;
      inputfather_node.GetAttr(ATTR_OFFSET, offset_a);
      funtcparam->SetFirstIndex(idx);
      funtcparam->SetSecondIndex(idx);
      funtcparam->SetDataType(inputfather_node->GetOpDesc()->MutableInputInputDesc(0)->GetDataType());
      tofuzednode.GetNode().SetAttr(ATTR_OFFSET, offset_a);
      tofuzednode.GetNode().SetAttr(ATTR_SCALE, scale_tmp);
      OPS_LOG_D("Fixpipe", "first_index = %d firstname = %s second_index = %d secondname = %s", funtcparam->GetFirstIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str(),
              funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      return m_opmaps_[funtcparam->GetInputName() + ":" + inputfather_node->GetType()];
    }
  }
  OPS_LOG_D("Fixpipe", "AddInputAntiStrategy default");
  return m_opmaps_["DEFAULT"];
}

FixPipeAddInputPtr FixpipeUtils::AddInputTwoUnitStrategy(const FixPipePassInfo &match_pass,
                                                        FixPipeFunctionParamPtr funtcparam,
                                                        const std::string &first_unitname,
                                                        const std::string &second_unitname) {
  OPS_LOG_D("Fixpipe", "AddInputTwoUnitStrategy input name = %s input indexdex = %d first_unitname = %s second_unitname = %s",
          funtcparam->GetInputName().c_str(), funtcparam->GetParaIndex(),
          first_unitname.c_str(), second_unitname.c_str());
  bool has_first_unit = false;
  bool has_second_unit = false;
  for (size_t idx = 1; idx < match_pass.m_opnodes.size(); idx++) {
    auto tofuzednode = match_pass.m_opnodes[idx];
    if (tofuzednode.GetBelongUnitType() == first_unitname) {
      funtcparam->SetFirstIndex(idx);
      has_first_unit = true;
    }
    if (tofuzednode.GetBelongUnitType() == second_unitname) {
      funtcparam->SetSecondIndex(idx);
      has_second_unit = true;
    }
  }
  std::string strategy_key = "DEFAULT";
  if (has_second_unit) {
    if (has_first_unit) {
      OPS_LOG_D("Fixpipe", "1.first_index = %d second_index = %d firstname = %ssecondname = %s", funtcparam->GetFirstIndex(),
              funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" +
                     match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType() + "_" +
                     match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType();
    } else {
      funtcparam->SetFirstIndex(funtcparam->GetSecondIndex());
      OPS_LOG_D("Fixpipe", "2.second_index = %d secondname = %s", funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" +
                     match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType();
    }
  } else {
    if (has_first_unit) {
      funtcparam->SetSecondIndex(funtcparam->GetFirstIndex());
      OPS_LOG_D("Fixpipe", "3.first_index = %d firstname = %s", funtcparam->GetFirstIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" +
                     match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType();
    }
  }
  OPS_LOG_D("Fixpipe", "AddInputTwoUnitStrategy strategy key is [%s]", strategy_key.c_str());
  auto iter = m_opmaps_.find(strategy_key);
  if (iter != m_opmaps_.end()) {
    return iter->second;
  }
  OPS_LOG_D("Fixpipe", "AddInputTwoUnitStrategy default");
  return m_opmaps_["DEFAULT"];
}

FixPipeAddInputPtr FixpipeUtils::AddInput2Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("quant_scale_0");
  funtcparam->SetDataType(ge::DT_UINT64);
  bool is_v350 = (PlatformAdapter::Instance().GetNpuArch() == NpuArch::DAV_3502);
  if (is_v350) {
    return AddInputTwoUnitStrategy(match_pass, funtcparam, kPreConv, kPreAct);
  } else {
    return AddInputSingleUnitStrategy(match_pass, funtcparam, kPreConv);
  } }
}

FixPipeAddInputPtr FixpipeUtils::AddInput3Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("relu_weight_0");
  funtcparam->SetDataType(ge::DT_FLOAT);
  return AddInputTwoUnitStrategy(match_pass, funtcparam, kRreConv, kRreAct);
}

FixPipeAddInputPtr FixpipeUtils::AddInput4Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("clip_value_0");
  return AddInputTwoUnitStrategy(match_pass, funtcparam, kRreConv, kRreAct);
}

FixPipeAddInputPtr FixpipeUtils::AddInput5Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("quant_scale_1");
  funtcparam->SetDataType(ge::DT_UINT64);
  return AddInputSingleUnitStrategy(match_pass, funtcparam, kPostQuant);
}

FixPipeAddInputPtr FixpipeUtils::AddInput6Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("relu_weight_1");
  funtcparam->SetDataType(ge::DT_FLOAT);
  return AddInputTwoUnitStrategy(match_pass, funtcparam, kPostAct, kPostQuant);
}

FixPipeAddInputPtr FixpipeUtils::AddInput7Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("clip_value_1");
  funtcparam->SetDataType(ge::DT_FLOAT16);
  return AddInputTwoUnitStrategy(match_pass, funtcparam, kPostAct, kPostQuant);
}

FixPipeAddInputPtr FixpipeUtils::AddInput8Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("anti_quant_scale");
  funtcparam->SetDataType(ge::DT_FLOAT16);
  return AddInputAntiStrategy(match_pass, funtcparam, kPostEltwise);
}

FixPipeAddInputPtr FixpipeUtils::AddInput9Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName("anti_quant_offset");
  return AddInputAntiStrategy(match_pass, funtcparam, kPostEltwise);
}

} 
} 

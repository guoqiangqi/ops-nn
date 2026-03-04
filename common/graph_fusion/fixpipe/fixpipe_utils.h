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

#ifndef GE_FIXPIPE_FIXPIPE_UTILS_H_
#define GE_FIXPIPE_FIXPIPE_UTILS_H_

#include <map>
#include <queue>
#include <stack>
#include <string>
#include <set>
#include <unordered_set>
#include <vector>
#include <memory>

#include "ge/ge_api.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "fixpipe/fixpipe_common.h"
#include "fixpipe/fixpipe_addinputstrategy.h"
#include "fixpipe/fixpipe_platform_adapter.h"
#include "common/inc/error_util.h"

namespace ge {
namespace fixpipe {

class FixpipeUtils {
 public:
  Status GetFixpipeNodeList(ge::GNode conv_node);
  Status SelectFixpipeNodeList(bool firstround_cut = true);
  Status CreateFixpipeNode(const std::string &pass_name, ge::Graph &graph, std::vector<ge::GNode> &new_nodes);

  void ClearPasses();
  bool ReadConfig(const bool &skip_trans);
  Status GenerateMatchedPasses(FixPipeNodeInfo &conv_node);
  Status ModfiyMatchedPasses(bool firstround_cut = true);

  std::vector<FixPipePassInfo> m_matchpasses_;
  std::vector<ge::GNode> not_support_fixpipe_fusion_nodes_;
  std::set<ge::GNode> m_toantiquantnodes_;
  std::vector<FixPipeUnit> m_idxtonodetypes_;
  std::map<std::string, FixPipeAddInputPtr> m_opmaps_;
  std::map<std::string, uint32_t> unitmapindex_;
  ge::CycleDetectorSharedPtr cycle_detector_ = nullptr;
  std::shared_ptr<FixPipeNodeInfo> cur_head_info_ = nullptr;

 private:
  Status CreateFixpipeCycleDetector(ge::GNode &conv_node);
  bool JudgeCachePass(const FixPipeNodeInfo &node, stack<uint32_t> &index, uint32_t &ret_index) const;
  Status JudgeIsMatch(const FixPipeNodeInfo &node, stack<uint32_t> &cur_index, uint32_t &ret_index) const;
  void GenerateMatchedPassesFromStack(const stack<FixPipeNodeInfo> &cur_pass,
                                      const uint32_t &pass_index, const uint32_t &cur_index);
  bool IsInWhitelist(const FixPipeNodeInfo &node) const;
  bool GetNodeIndex(const FixPipeNodeInfo &node, const uint32_t &index) const;
  void GetFusionNodes(const stack<FixPipeNodeInfo> &cur_pass, std::vector<ge::GNode> &fusion_nodes) const;
  std::string GetCubeType(const stack<FixPipeNodeInfo> &cur_pass) const;
  std::string GetMergeInputNodeType(const ge::GNode &merge_node) const;
  void GenerateMatchedPassesImpl(FixPipeNodeInfo &node, FixpipeMatchParams &fp_mch_params);
  void ChangeOrInsertPass(FixPipePassInfo &tmp_pass);
  uint32_t GetUnitIndex(const FixPipePassInfo &fixpipe_pass, const FixPipeNodeInfo &fixpipe_node);
  Status ModfiyMatchedPasseSecRound();
  void GenerateSinglePass(ge::GNode &cube_node,
                          std::vector<std::vector<ge::GNode>> &matched_pass,
                          std::unordered_set<ge::GNode> &fixpipe_nodes) const;
  void GeneratePass(ge::GNode &cube_node, ge::GNode &branch_node,
                    std::vector<std::vector<ge::GNode>> &matched_pass,
                    std::unordered_set<ge::GNode> &fixpipe_nodes) const;
  void GenerateFixpipePasses(std::vector<std::vector<ge::GNode>> &matched_pass,
                             std::map<ge::GNode, FixPipeNodeInfo> &fixpipe_info);
  Status FiltrNodeStrategy(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForTransData(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForRelu(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForCast(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForEltWise(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForQuant(const FixPipeNodeInfo &cur_node, const FixPipeNodeInfo &prenode) const;
  bool IsConfictWithSkipConfig(std::stack<uint32_t> index, const uint32_t &ret_index) const;
  bool IsConfictWithSkipConfig(const std::vector<uint32_t> &index, const uint32_t &ret_index) const;
  bool IsConfictWithSkipConfig(const FixPipePassInfo &cur_pass, const uint32_t &ret_index) const;
  std::string GetEltWiseType(const FixPipeNodeInfo &node) const;
  bool PreCachePass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const;
  bool PreMatchAcorrdingToPass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const;
  Status RelinkOpEdges(FixPipeNodeInfo &head_node,
                       const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode);
  bool IsNodeInPass(const std::vector<FixPipeNodeInfo> &fixednodeids, const ge::GNode input_node) const;
  ge::GNode CreateFixpipeNode(const FixPipePassInfo &match_pass, const FixPipeNodeInfo &head_node,
                              ge::Graph &graph) const;
  bool NeedToCutPass(FixPipePassInfo &m_pass) const;
  Status AddInputs(ge::Graph &graph, const FixPipePassInfo &match_pass,
                   ge::GNode fixpipenode, std::vector<ge::GNode> &new_nodes);
  Status AddInputDesc(ge::OpDescPtr cur_new_fixpipeopdesc) const;
  Status RelinkHeadEdges(FixPipeNodeInfo &head_node, FixPipeNodeInfo &fixpipeenhancenode) const;
  Status RelinkOutputEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) const;
  Status RelinkEltWiseEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode);
  Status RelinkEltWiseEdgesImpl(const FixPipePassInfo &match_pass, FixPipeNodeInfo &tofuzednode,
                                FixPipeNodeInfo &fixpipeenhancenode);
  Status RelinkOtherEltWiseEdges(ge::OutDataAnchorPtr peer_anchor, const FixPipeNodeInfo &tofuzednode,
                                 FixPipeNodeInfo &fixpipeenhancenode, ge::GNode inputfather_node) const;
  Status RelinkAntiEltWiseEdges(ge::GNode inputfather_node, const FixPipeNodeInfo &tofuzednode,
                                FixPipeNodeInfo &fixpipeenhancenode);
  Status DeleteToFusedNodeEdge(ge::Graph &graph, const FixPipePassInfo &match_pass,
                               std::set<ge::GNode> &todeletenode) const;
  Status DeleteNode(const std::set<ge::GNode> &todeletenode);
  Status InitInput();
  Status InitInput2();
  Status InitInput3();
  Status InitInput4();
  Status InitInput5();
  Status InitInput6();
  Status InitInput7();
  Status InitInput8();
  Status InitInput9();
  Status InitInputDefault();
  FixPipeAddInputPtr AddInputStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput2Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput3Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput4Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput5Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput6Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput7Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput8Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput9Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInputAntiStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam,
                                          const std::string &first_unitname);
  FixPipeAddInputPtr AddInputSingleUnitStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam,
                                                const std::string &first_unitname);
  FixPipeAddInputPtr AddInputTwoUnitStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam,
                                             const std::string &first_unitname,
                                             const std::string &second_unitname);
  Status FusionImpl(const std::string &pass_name, FixPipeNodeInfo &head_node, ge::Graph &graph, std::vector<ge::GNode> &new_nodes);
  void CollectSwitchMergeNodes(const ge::GNode &cube_node, std::vector<ge::GNode> &fixpipe_nodes) const;
  void CollectFixpipe(const ge::GNode &cube_node, std::vector<ge::GNode> &fixpipe_nodes) const;
  void CommonCollectFixpipeRelativeNodes(const ge::GNode &node,
                                         std::vector<ge::GNode> &fixpipe_nodes) const;
  void SetFixpipeRealtiveNodeScopeId(const ge::GNode &node) const;
  void UpdateCycleDetection(const ge::GNode &fixpipe_node, const std::vector<ge::GNode> &original_nodes);

  template <typename... Args>
  void PrintNodeFilterReason(const FixPipeNodeInfo &node, const Args &...args) const;

  Status CheckEltWiseShapeIsSame(const FixPipeNodeInfo &node, const ge::GeTensorDescPtr &input_desc0,
                                 const ge::GeTensorDescPtr &input_desc1) const;
  uint32_t GetFixpipeAtomicId() const;
};

}  // namespace fixpipe
}  // namespace ge

#endif  // GE_FIXPIPE_FIXPIPE_UTILS_H_

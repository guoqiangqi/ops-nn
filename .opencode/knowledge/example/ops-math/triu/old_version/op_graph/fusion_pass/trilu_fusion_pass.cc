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

/*
 * \file trilu_fusion_pass.cc
 * \brief fusion pass  
 *                                    upper?
 *        x,                    0  /          \ 1
 *      k(input),                 /            \
 *      upper(attr)       x, diagonal(attr)   x, diagonal(attr)        
 *        |                      |                    |         
 *        |                      |                    |            
 *      Trilu   =====>          Tril                 Triu     
 *        |                      |                    |
 *        |                      |                    |
 *        y                      y                    y
 */

#include "trilu_fusion_pass.h"

#include <iostream>

#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph/utils/node_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "graph_optimizer/fusion_common/fusion_turbo.h"
#include "platform/platform_info.h"
#include "anchor_util.h"
#include "op_log.h"
#include "pattern_fusion_util.h"
#include "fusion_common_utils.h"
#include "tbe_fusion_pass_util.h"
#include "tbe_ops_pass_util.h"
#include "op_common_util.h"
#include "util_common.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "error_util.h"
#include "securec.h"


using namespace std;
using namespace ge;

namespace fe {
static const string PATTERN_TRILU = "Trilu";
static const string PATTERN_TRIL = "Tril";
static const string PATTERN_TRIU = "Triu";
static const string ATTR_UPPER = "upper";
static const std::set<std::string> TriluSupportSocList = {"Ascend310B","Ascend310P","Ascend910"};

std::vector<FusionPattern*> TriluFusionPass::DefinePatterns() {
  OP_LOGD(FUSED_OP_TYPE, "Define TriluFusionPass pattern begin.");
  vector<FusionPattern*> patterns;
  FusionPattern* pattern = new (std::nothrow) FusionPattern("TriluFusionPass");
  FUSION_PASS_CHECK(pattern == nullptr, OP_LOGE(FUSED_OP_TYPE, "New a pattern object failed."), return patterns);
  pattern->AddOpDesc(PATTERN_TRILU, {PATTERN_TRILU}).SetOutput(PATTERN_TRILU);
  patterns.push_back(pattern);
  OP_LOGD(FUSED_OP_TYPE, "Define TriluFusionPass pattern end.");
  return patterns;
}

bool TriluFusionPass::IsSupportSoc() const {
  // do soc check
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  FUSION_PASS_CHECK(
    PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
    OP_LOGW("Trilu", "platform info not available, will process as not regbase arch."), return true);
  const string soc = platform_info.str_info.short_soc_version;
  FUSION_PASS_CHECK(TriluSupportSocList.count(soc) == 0 && !IsSupportBf16(),
    OP_LOGI("Trilu", "soc is [%s], not supported this fusion pass.", soc.c_str()), return false);
  return true;
}

Status TriluFusionPass::GetDiagonalValue(ge::NodePtr& src_node, ge::OpDescPtr src_desc_ptr, ge::Operator src_op) {
  // get diagonal anchor
  ge::InDataAnchorPtr diagonal_in_anchor = src_node->GetInDataAnchor(1);
  FUSION_PASS_CHECK(diagonal_in_anchor == nullptr,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Node:%s input data anchor 1 is nullptr.", src_desc_ptr->GetName().c_str()),
                    return FAILED);
  ge::OutDataAnchorPtr diagonal_peer_out_anchor = diagonal_in_anchor->GetPeerOutAnchor();
  bool is_optional_diagonal = diagonal_peer_out_anchor != nullptr;

  if (is_optional_diagonal) {
    // get diagonal tensordesc
    ge::GeTensorDesc diagonal_desc = src_desc_ptr->GetInputDesc(1);
    auto diagonal_shape = diagonal_desc.GetShape().GetDims();
    auto diagonal_dim = diagonal_shape.size();
    // diagonal shape check
    FUSION_PASS_CHECK((!(diagonal_dim == 0 || (diagonal_dim == 1 && diagonal_shape[0] == 1))),
                      OP_LOGW(FUSED_OP_TYPE.c_str(), "Node:%s has invalid input k shape.", src_desc_ptr->GetName().c_str()),
                      return FAILED);
    // get tensor data
    Tensor const_data;
    if (src_op.GetInputConstData("k", const_data) == GRAPH_SUCCESS) {
      int32_t diagonal_const_val = 0;
      auto diagonal_tensor_desc = src_op.GetInputDescByName("k");
      DataType diagonal_dtype = diagonal_tensor_desc.GetDataType();
      uint8_t* const_data_ptr = const_data.GetData();

      FUSION_PASS_CHECK(const_data_ptr == nullptr,
                        OP_LOGW(FUSED_OP_TYPE.c_str(), "Get dimension const data failed."),
                        return FAILED);
      FUSION_PASS_CHECK(!(diagonal_dtype == DT_INT32 || diagonal_dtype == DT_INT64),
                        OP_LOGW(FUSED_OP_TYPE.c_str(), "Input k only support int32/int64(will be cast to int32) in AICORE"),
                        return FAILED);
      if (diagonal_dtype == DT_INT32) {
        diagonal_const_val = *(reinterpret_cast<int32_t*>(const_data_ptr));
      } else if (diagonal_dtype == DT_INT64) {
        diagonal_const_val = static_cast<int32_t>(*(reinterpret_cast<int64_t*>(const_data_ptr)));
      }
      diagonal_inner = diagonal_const_val;
      OP_LOGI(FUSED_OP_TYPE.c_str(), "Get k tensor data success, set to: %d", diagonal_inner);
    } else {
      OP_LOGW(FUSED_OP_TYPE.c_str(), "Failed to get k tensor data");
      return FAILED;
    }
  } else {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "No optional k input, set to default(0)");
    diagonal_inner = 0;
  }
  return SUCCESS;
}

Status TriluFusionPass::MoveControlEdge(ge::NodePtr& src_node, ge::NodePtr& dst_node) {
  // move input control edges
  if (src_node->GetInControlAnchor() != nullptr) {
    OP_LOGI("MoveControlEdge", "will move in Control from src_node to dst_node.");
    for (auto out_control_anchor : src_node->GetInControlAnchor()->GetPeerOutControlAnchors()) {
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(out_control_anchor, dst_node->GetInControlAnchor()) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT("MoveControlEdge", "AddEdge in control edge failed."),
                        return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(out_control_anchor, src_node->GetInControlAnchor()) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT("MoveControlEdge", "RemoveEdge in control edge failed."),
                        return FAILED);
    }
  }

  // move output control edges
  if (src_node->GetOutControlAnchor() != nullptr) {
    OP_LOGI("MoveControlEdge", "will move output Control from src_node to dst_node.");
    for (auto in_control_anchor : src_node->GetOutControlAnchor()->GetPeerInControlAnchors()) {
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(src_node->GetOutControlAnchor(), in_control_anchor) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT("MoveControlEdge", "Remove out control edge failed."),
                        return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(dst_node->GetOutControlAnchor(), in_control_anchor) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT("MoveControlEdge", "Add out control edge failed."),
                        return FAILED);
    }
  }
  return SUCCESS;
}

Status TriluFusionPass::FuseNode(ge::ComputeGraph& graph, ge::NodePtr& src_node, const string dst_node_str, vector<ge::NodePtr>& fusion_nodes) {
  // new triu/tril desc
  ge::OpDescPtr dst_desc_ptr = nullptr;
  FUSION_PASS_MAKE_SHARED((dst_desc_ptr = std::make_shared<ge::OpDesc>(src_node->GetName() + '_' + dst_node_str, dst_node_str)),
                          return INTERNAL_ERROR);
  FUSION_PASS_CHECK(dst_desc_ptr->AddInputDesc("x", src_node->GetOpDesc()->GetInputDesc(0)) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "update %s input x failed.", dst_node_str.c_str()),
                    return FAILED);
  FUSION_PASS_CHECK(dst_desc_ptr->AddOutputDesc("y", src_node->GetOpDesc()->GetOutputDesc(0)) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "update %s output y failed.", dst_node_str.c_str()),
                    return FAILED);
  // set attr diagonal value
  ;
  FUSION_PASS_CHECK(!ge::AttrUtils::SetInt(dst_desc_ptr, "diagonal", diagonal_inner),
                  VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Set diagonal attr failed"),
                  return FAILED);

  ge::NodePtr dst_node = graph.AddNode(dst_desc_ptr);
  FUSION_PASS_CHECK(dst_node == nullptr,
                    OP_LOGE(FUSED_OP_TYPE, "New %s node failed.", dst_node_str.c_str()),
                    return FAILED);
  fusion_nodes.emplace_back(dst_node);

  // move input edges
  auto input_peer_anchor = src_node->GetInDataAnchor(0)->GetPeerOutAnchor();
  FUSION_PASS_CHECK(input_peer_anchor == nullptr,
                    OP_LOGE("FuseNode", "input_peer_anchor is nullptr, will return failed."), return FAILED);
  FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(input_peer_anchor, src_node->GetInDataAnchor(0)) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT("FuseNode", "Remove input edge failed."), return FAILED);
  FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(input_peer_anchor, dst_node->GetInDataAnchor(0)) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT("FuseNode", "Add input edge failed."), return FAILED);
  // move output edges
  for (auto output_peer_anchor : src_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(src_node->GetOutDataAnchor(0), output_peer_anchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT("FuseNode", "Remove out data edge failed."), return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(dst_node->GetOutDataAnchor(0), output_peer_anchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT("FuseNode", "Add out data edge failed."), return FAILED);
  }
  // move control edges
  FUSION_PASS_CHECK(MoveControlEdge(src_node, dst_node) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(),
                      "MoveControlEdge from trilu to %s failed.", dst_node_str.c_str()),
                    return FAILED);
  return SUCCESS;
}

Status TriluFusionPass::Fusion(ge::ComputeGraph& graph, Mapping& mapping, std::vector<ge::NodePtr>& fusion_nodes) {
  // get node ptr
  ge::NodePtr trilu_node = GetNodeFromMapping(PATTERN_TRILU, mapping);
  FUSION_PASS_CHECK(trilu_node == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Trilu node is null"),
                    return PARAM_INVALID);
  string trilu_node_type = trilu_node->GetType();

  // get opdesc
  ge::OpDescPtr in_op_desc_ptr = trilu_node->GetOpDesc();
  FUSION_PASS_CHECK(in_op_desc_ptr == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Trilu OpDesc is null, fusion failed."),
                    return PARAM_INVALID);

  // get operator
  ge::Operator op_trilu = ge::OpDescUtils::CreateOperatorFromNode(trilu_node);
  OP_LOGI(FUSED_OP_TYPE.c_str(), "Node %s begin fusion.", in_op_desc_ptr->GetName().c_str());

  // perform SoC check
  FUSION_PASS_CHECK(!IsSupportSoc(),
                    OP_LOGW(FUSED_OP_TYPE, "SocVersion not supported, will return FAILED."),
                    return FAILED);
  // get diagonal tensor value
  FUSION_PASS_CHECK(GetDiagonalValue(trilu_node, in_op_desc_ptr, op_trilu) != SUCCESS,
                    OP_LOGW(FUSED_OP_TYPE, "GetDiagonalValue failed, will return FAILED."),
                    return FAILED);

  int32_t upper = 0;
  FUSION_PASS_CHECK(op_trilu.GetAttr(ATTR_UPPER.c_str(), upper) == ge::GRAPH_FAILED,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Get attr %s to node %s unsuccessful.",
                    ATTR_UPPER.c_str(), in_op_desc_ptr->GetName().c_str()),
                    return FAILED);
  if (upper == 0) {
    FUSION_PASS_CHECK(FuseNode(graph, trilu_node, PATTERN_TRIL, fusion_nodes) != SUCCESS,
                      OP_LOGW(FUSED_OP_TYPE, "FuseNode from trilu to tril failed, will return FAILED."),
                      return FAILED);
  } else if (upper == 1) {
    FUSION_PASS_CHECK(FuseNode(graph, trilu_node, PATTERN_TRIU, fusion_nodes) != SUCCESS,
                      OP_LOGW(FUSED_OP_TYPE, "FuseNode from trilu to triu failed, will return FAILED."),
                      return FAILED);
  } else {
    OP_LOGW(FUSED_OP_TYPE.c_str(), "Attr upper only supports 1 or 0, got %d, will return FAILED.", upper);
    return FAILED;
  }

  FUSION_PASS_CHECK(ge::GRAPH_SUCCESS != graph.RemoveNode(trilu_node),
                  OP_LOGE(FUSED_OP_TYPE.c_str(), "Remove original node:%s failed", in_op_desc_ptr->GetName().c_str()),
                  return FAILED);
  return SUCCESS;
}

REG_PASS("TriluFusionPass", BUILT_IN_GRAPH_PASS, TriluFusionPass, 0x4);
}  // namespace fe


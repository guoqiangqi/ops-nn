/*
* Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
*/

/*!
 * \file add_layer_norm_fusion_pass.cpp
 * \brief add layer norm fusion pass
 */
#include <vector>
#include <string>
#include <map>
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/node_utils_ex.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "op_log.h"
#include "error_util.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "pattern_fusion_util.h"
#include "fusion_common_utils.h"
#include "fp16_t.hpp"
#include "platform/platform_info.h"
#include "add_layer_norm_fusion_pass.h"

static constexpr int LAYERNORM_MEAN_OUTPUT_IDX = 1;
static constexpr int LAYERNORM_RSTD_OUTPUT_IDX = 2;
static constexpr int ADD_LAYERNORM_X_OUTPUT_IDX = 2;
static const int32_t LNV4_NORM_SHAPE_INPUT_IDX = 1;
static const int32_t LNV4_GAMMA_INPUT_IDX = 2;
static const int32_t LNV4_BETA_INPUT_IDX = 3;

using namespace ge;
namespace fe {
static const char* LAYERNORM = "LayerNorm";
static const char* LAYERNORMV3 = "LayerNormV3";
static const char* LAYERNORMV4 = "LayerNormV4";
static const char* ADD = "Add";
static const char* CAST = "Cast";
static const char* RESHAPE = "Reshape";

static const std::string PATTERN_LAYERNORM = "LayerNorm";
static const std::string PATTERN_ADD = "Add";        // add before layenorm
static const std::string PATTERN_BIAS_ADD = "Add1";  // add before PATTERN_ADD
static const std::string PATTERN_CAST0 = "Cast0";    // cast between add and layernorm
static const std::string PATTERN_CAST1 = "Cast1";    // cast for y out

static const std::string ADDLAYERNORM = "AddLayerNorm";

static const std::string ALLOW_MIX_PRECISION = "allow_mix_precision";
static const std::string ALLOW_MIX_PRECISION_FP16 = "allow_mix_precision_fp16";


/**
 * @brief Define fusion AddLayerNorm pattern (with bias and y cast)
 * @details  Only support 910_93
 *                     Add
 *                      |
 *                     Add
 *                      |
 *                     Cast
 *                      |
 *                  LayerNorm  ==>  AddLayerNorm(with bias)
 *                      |                |
 *                     Cast             Cast
 */
void AddLayerNormFusionPass::DefineThirdPattern(vector<FusionPattern*>& patterns) {
  PlatformInfo platformInfo;
  OptionalInfo optionalInfo;
  FUSION_PASS_CHECK(
      PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(ADDLAYERNORM.c_str(), "Get platformInfo failed."), return );
  auto cur_soc_version = platformInfo.str_info.short_soc_version;
  if (cur_soc_version != "Ascend910_93" && !IsRegBase()) {
    OP_LOGI(ADDLAYERNORM.c_str(), "Platform soc version is %s, not Ascend910_93, or not regbase arch.",
            optionalInfo.soc_version.c_str());
    return;
  }
  FusionPattern* pattern = new (std::nothrow) FusionPattern("AddLayerNormFusionPass");
  FUSION_PASS_CHECK(pattern == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "New addlayernorm pattern object failed."),
                    return );
  pattern->AddOpDesc(PATTERN_BIAS_ADD, {ADD})
      .AddOpDesc(PATTERN_ADD, {ADD})
      .AddOpDesc(PATTERN_CAST0, {CAST})
      .AddOpDesc(PATTERN_LAYERNORM, {LAYERNORM, LAYERNORMV3, LAYERNORMV4})
      .AddOpDesc(PATTERN_CAST1, {CAST})
      .SetInputs(PATTERN_ADD, {PATTERN_BIAS_ADD})
      .SetInputs(PATTERN_CAST0, {PATTERN_ADD})
      .SetInputs(PATTERN_LAYERNORM, {PATTERN_CAST0})
      .SetInputs(PATTERN_CAST1, {PATTERN_LAYERNORM})
      .SetOutput(PATTERN_CAST1);
  patterns.push_back(pattern);
}

vector<FusionPattern*> AddLayerNormFusionPass::DefinePatterns() {
  vector<FusionPattern*> patterns;

  DefineThirdPattern(patterns);

  FusionPattern* pattern = new (std::nothrow) FusionPattern("AddLayerNormFusionPass");
  FUSION_PASS_CHECK(pattern == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "new a pattern object failed."),
                    return patterns);
  OP_LOGI(FUSED_OP_TYPE.c_str(), "Start define AddLayerNormFusionPass pattern");
  pattern->AddOpDesc(PATTERN_ADD, {ADD})
      .AddOpDesc(PATTERN_LAYERNORM, {LAYERNORM, LAYERNORMV3, LAYERNORMV4})
      .SetInputs(PATTERN_LAYERNORM, {PATTERN_ADD})
      .SetOutput(PATTERN_LAYERNORM);
  patterns.push_back(pattern);

  FusionPattern* pattern2 = new (std::nothrow) FusionPattern("AddLayerNormFusionPass");
  FUSION_PASS_CHECK(pattern2 == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "new a pattern object failed."),
                    return patterns);
  pattern2->AddOpDesc(PATTERN_ADD, {ADD})
      .AddOpDesc(PATTERN_CAST0, {CAST})
      .AddOpDesc(PATTERN_LAYERNORM, {LAYERNORM, LAYERNORMV3, LAYERNORMV4})
      .SetInputs(PATTERN_CAST0, {PATTERN_ADD})
      .SetInputs(PATTERN_LAYERNORM, {PATTERN_CAST0})
      .SetOutput(PATTERN_LAYERNORM);
  patterns.push_back(pattern2);

  OP_LOGI(FUSED_OP_TYPE.c_str(), "Define AddLayerNormFusionPass pattern end");
  return patterns;
}

bool AddLayerNormFusionPass::CheckIsLayerNormV3(const AddLayerNormThirdPattenNodes &addlayernormNodes) const {
  // Judge if LayerNorm node is LayerNormV3
  FUSION_PASS_CHECK(addlayernormNodes.layernormNode_->GetType() != "LayerNormV3",
                    OP_LOGI(FUSED_OP_TYPE.c_str(), "LayerNorm node is not LayerNormV3"), return false);
  return true;
}

bool AddLayerNormFusionPass::CheckThirdPatternNodeNotFusion(const AddLayerNormThirdPattenNodes &addlayernormNodes) const {
  // Judge if add node is replaced by addlayernorm
  ge::NodePtr layernormInput0 = addlayernormNodes.layernormNode_->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
  FUSION_PASS_CHECK(layernormInput0->GetType() == "AddLayerNorm",
                    OP_LOGI(FUSED_OP_TYPE.c_str(), "Add node is replaced by AddLayerNorm!"), return false);
  return true;
}

bool AddLayerNormFusionPass::CheckThirdPatternPosition(const AddLayerNormThirdPattenNodes &addlayernormNodes) const {
  // Check node connect position
  // 1. Cast_x_node must be layernorm_node input 0
  auto layernormInput0Node = FusionTurbo::GetPeerOutNode(addlayernormNodes.layernormNode_, 0);
  FUSION_PASS_CHECK(layernormInput0Node == nullptr,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Layernorm input0 node is null."),
                    return false);
  FUSION_PASS_CHECK(addlayernormNodes.castXNode_ != layernormInput0Node,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Layernorm input0 node not cast_x_node"),
                    return false);

  // 2. Cast_y_node must be layernorm_node output 0
  auto layernormOutputNodes = FusionTurbo::GetPeerInNodes(addlayernormNodes.layernormNode_, 0);
  auto layernormOutput0Node = layernormOutputNodes[0];
  FUSION_PASS_CHECK(layernormOutput0Node == nullptr,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Layernorm output0 node is null."),
                    return false);
  FUSION_PASS_CHECK(addlayernormNodes.castYNode_ != layernormOutput0Node,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Layernorm output0 node not cast_y_node"),
                    return false);

  // Check node output num
  auto biasAddOutputs = FusionTurbo::GetPeerInNodes(addlayernormNodes.addBiasNode_, 0);
  FUSION_PASS_CHECK(biasAddOutputs.size() != 1,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Node [%s] output have more than 1 out nodes.",
                            addlayernormNodes.addBiasNode_->GetName().c_str()),
                    return false);
  auto addlayernormYOutputs = FusionTurbo::GetPeerInNodes(addlayernormNodes.layernormNode_, 0);
  FUSION_PASS_CHECK(addlayernormYOutputs.size() != 1,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Node [%s] y output have more than 1 out nodes.",
                            addlayernormNodes.layernormNode_->GetName().c_str()),
                    return false);

  // Check cast x not have ctl edge
  FUSION_PASS_CHECK(FusionTurbo::HasControl(addlayernormNodes.castXNode_),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Third pattern not support cast x node have ctl edge."),
                    return false);

  return true;
}

bool AddLayerNormFusionPass::CheckThirdPatternAllInputShape(const AddLayerNormThirdPattenNodes &addlayernormNodes,
                                                            AddLayerNormThirdPattenInputs &addlayernormInputs) {
  int32_t biasInputIndex = 0;
  int32_t addInputIndex = 0;
  auto& addBiasInput0Shape = addlayernormNodes.addBiasNode_->GetOpDesc()->GetInputDesc(0).GetShape();
  auto& addBiasInput1Shape = addlayernormNodes.addBiasNode_->GetOpDesc()->GetInputDesc(1).GetShape();

  FUSION_PASS_CHECK(addBiasInput0Shape.IsUnknownShape() && addBiasInput1Shape.IsUnknownShape(),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Third pattern only support static shape."),
                    return false);
  FUSION_PASS_CHECK(addBiasInput0Shape == addBiasInput1Shape,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Third pattern not support element-wise add."),
                    return false);

  // Get add input index
  auto addX1X2Input0Node = FusionTurbo::GetPeerOutNode(addlayernormNodes.addX1X2Node_, 0);
  FUSION_PASS_CHECK(addX1X2Input0Node == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add x1x2 input0 node is null."),
                    return false);
  addInputIndex = (addlayernormNodes.addBiasNode_ == addX1X2Input0Node) ? 1 : 0;

  // Get bias add input index
  int64_t addBiasInput0ShapeSize = addBiasInput0Shape.GetShapeSize();
  int64_t addBiasInput1ShapeSize = addBiasInput1Shape.GetShapeSize();
  FUSION_PASS_CHECK((addBiasInput0ShapeSize == 0) || (addBiasInput0ShapeSize == -1) ||
                    (addBiasInput1ShapeSize == 0) || (addBiasInput1ShapeSize == -1),
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Get add bias shape size failed."),
                    return false);
  biasInputIndex = (addBiasInput0ShapeSize > addBiasInput1ShapeSize) ? 1 : 0;

  // Config all inputs
  addlayernormInputs.x1Input_ = {addlayernormNodes.addX1X2Node_, addInputIndex, PEER};
  addlayernormInputs.x2Input_ = {addlayernormNodes.addBiasNode_, 1 - biasInputIndex, PEER};
  addlayernormInputs.biasInput_ = {addlayernormNodes.addBiasNode_, biasInputIndex, PEER};
  addlayernormInputs.gammaInput_ = {addlayernormNodes.layernormNode_, 1 + int32_t(is_lnv4), PEER};
  addlayernormInputs.betaInput_ = {addlayernormNodes.layernormNode_, 2 + int32_t(is_lnv4), PEER};

  // Check x1/x2/bias shape
  auto x1Shape = GetNodeIndexShape(addlayernormInputs.x1Input_);
  auto x2Shape = GetNodeIndexShape(addlayernormInputs.x2Input_);
  auto biasShape = GetNodeIndexShape(addlayernormInputs.biasInput_);

  FUSION_PASS_CHECK(!(x1Shape == x2Shape),
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Only support x1/x2 have same shape."),
                    return false);
  FUSION_PASS_CHECK(x1Shape.GetDims().back() != biasShape.GetDims().back(),
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Only support x1/x2/bias shape have same last dim."),
                    return false);
  FUSION_PASS_CHECK((is_lnv4 && x1Shape.GetDimNum() < biasShape.GetDimNum()),
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Only support dim of bias larger than dim of x."),
                    return false);
  // Check beta/gamma shape
  auto gammaShape = GetNodeIndexShape(addlayernormInputs.gammaInput_);
  auto betaShape = GetNodeIndexShape(addlayernormInputs.betaInput_);
  FUSION_PASS_CHECK((gammaShape.GetDimNum() != 1) ||
                    !(gammaShape == betaShape),
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Only support gamma/beta shape must one dim, and be equal."),
                    return false);
  FUSION_PASS_CHECK((gammaShape.GetDim(0) != x1Shape.GetDims().back()),
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Only support gamma/x shape have same last dim."),
                    return false);

  return true;
}

bool AddLayerNormFusionPass::CheckThirdPatternAllInputDtype(const AddLayerNormThirdPattenInputs &addlayernormInputs) const {
  auto x1DataType = GetNodeIndexDataType(addlayernormInputs.x1Input_);
  auto x2DataType = GetNodeIndexDataType(addlayernormInputs.x2Input_);
  auto biasDataType = GetNodeIndexDataType(addlayernormInputs.biasInput_);
  auto gammaDataType = GetNodeIndexDataType(addlayernormInputs.gammaInput_);
  auto betaDataType = GetNodeIndexDataType(addlayernormInputs.betaInput_);

  FUSION_PASS_CHECK(!((x1DataType == x2DataType) &&
                      (x1DataType == biasDataType) &&
                      ((x1DataType == DT_FLOAT16) || (x1DataType == DT_BF16))),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Third pattern only support x1/x2/bias fp16/bf16"),
                    return false);
  FUSION_PASS_CHECK(!((gammaDataType == betaDataType) &&
                      (gammaDataType == DT_FLOAT)),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Third pattern only support gamma/beta fp32"),
                    return false);
  return true;
}

bool AddLayerNormFusionPass::CheckThirdPatternAllAttr(const AddLayerNormThirdPattenNodes &addlayernormNodes,
                                                      const AddLayerNormThirdPattenInputs &addlayernormInputs) {
  Operator opLayernorm = ge::OpDescUtils::CreateOperatorFromNode(addlayernormNodes.layernormNode_);
  int beginNormAxis;
  if (is_lnv4) {
    FUSION_PASS_CHECK(GetLNV4BeginNormAxis(addlayernormNodes.layernormNode_, beginNormAxis) != SUCCESS,
                      OP_LOGD(FUSED_OP_TYPE, "GetLNV4BeginNormAxis return not change."),
                      return false);
  } else {
    opLayernorm.GetAttr("begin_norm_axis", beginNormAxis);
  }
  int x1LastDim = static_cast<int>(GetNodeIndexDesc(addlayernormInputs.x1Input_).GetShape().GetDimNum()) - 1;
  bool isAxisLastDim = (beginNormAxis == -1) ||
                       (beginNormAxis == x1LastDim);
  if (!isAxisLastDim) {
    OP_LOGW(FUSED_OP_TYPE.c_str(), "Begin_norm_axis must be -1 or last axis, not change");
    return false;
  }
  return true;
}

bool AddLayerNormFusionPass::CheckThirdPattern(AddLayerNormThirdPattenNodes &addlayernormNodes,
                                               AddLayerNormThirdPattenInputs &addlayernormInputs, Mapping& mapping) {
  // Check node
  // Get node from patten
  addlayernormNodes.addBiasNode_ = GetNodeFromMapping(PATTERN_BIAS_ADD, mapping);
  addlayernormNodes.addX1X2Node_ = GetNodeFromMapping(PATTERN_ADD, mapping);
  addlayernormNodes.castXNode_ = GetNodeFromMapping(PATTERN_CAST0, mapping);
  addlayernormNodes.layernormNode_ = GetNodeFromMapping(PATTERN_LAYERNORM, mapping);
  addlayernormNodes.castYNode_ = GetNodeFromMapping(PATTERN_CAST1, mapping);

  // 1. Check all node in this patten not null and not fusion
  FUSION_PASS_CHECK(!CheckAllNodeNotNull(mapping) || !CheckThirdPatternNodeNotFusion(addlayernormNodes),,
                    return false);
  // 2. Check all node position
  FUSION_PASS_CHECK(!CheckThirdPatternPosition(addlayernormNodes),,
                    return false);
  // Check input
  // 3. Check all input shape
  FUSION_PASS_CHECK(!CheckThirdPatternAllInputShape(addlayernormNodes, addlayernormInputs),,
                    return false);
  // 4. Check all input dtype
  FUSION_PASS_CHECK(!CheckThirdPatternAllInputDtype(addlayernormInputs),,
                    return false);
  // 5. Check all attr
  FUSION_PASS_CHECK(!CheckThirdPatternAllAttr(addlayernormNodes, addlayernormInputs),,
                    return false);

  return true;
}

bool AddLayerNormFusionPass::CheckThirdPatternNeedAddCast(const AddLayerNormThirdPattenNodes &addlayernormNodes) const {
  // if cast x node have muti out, need add cast node after addlayernorm x out.
  auto CastXOutputs = FusionTurbo::GetPeerInNodes(addlayernormNodes.castXNode_, 0);
  FUSION_PASS_CHECK(CastXOutputs.size() != 1,
                    OP_LOGI(FUSED_OP_TYPE.c_str(),
                            "Input node [%s] have more than 1 out, need add cast node after addlayernorm x out.",
                            addlayernormNodes.castXNode_->GetName().c_str()),
                    return true);

  OP_LOGI(FUSED_OP_TYPE.c_str(),
          "Input node [%s] have 1 out, no need add cast node after addlayernorm x out.",
          addlayernormNodes.castXNode_->GetName().c_str());
  return false;
}

Status AddLayerNormFusionPass::FusionThirdPatternAddCastNode(AddLayerNormThirdPattenNodes &addlayernormNodes,
                                                             AddLayerNormThirdPattenInputs &addlayernormInputs,
                                                             NodePtr &newCastXNode, NodePtr &newAddaddlayernormNode,
                                                             ge::ComputeGraph& graph) {
  OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter FusionThirdPatternAddCastNode.");

  // Create OP Desc for CAST X
  std::shared_ptr<ge::OpDesc> castXDesc = nullptr;
  FUSION_PASS_MAKE_SHARED(
    (castXDesc = std::make_shared<ge::OpDesc>(addlayernormNodes.layernormNode_->GetName() + "/X_" + CAST, CAST)),
    return FAILED);
  FUSION_PASS_CHECK(nullptr == castXDesc,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "X cast_desc is null, fusion failed."),
                    return PARAM_INVALID);
  // Update new cast x node desc
  // 1. Add input desc for cast x by addaddlayernorm desc
  auto castXInputDesc = newAddaddlayernormNode->GetOpDesc()->GetOutputDesc(0).Clone();
  castXInputDesc.SetDataType(GetNodeIndexDataType(addlayernormInputs.x1Input_));
  FUSION_PASS_CHECK(castXDesc->AddInputDesc(0, castXInputDesc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add x cast input_desc failed."),
                    return FAILED);
  // 2. Add output desc for cast x by addaddlayernorm desc
  ge::GeTensorDesc castXOutputDesc = newAddaddlayernormNode->GetOpDesc()->GetOutputDesc(0).Clone();
  FUSION_PASS_CHECK(castXDesc->AddOutputDesc("x", castXOutputDesc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add x cast output_desc failed."),
                    return FAILED);

  // Add node
  newCastXNode = graph.AddNode(castXDesc);
  ge::AttrUtils::SetInt(newCastXNode->GetOpDesc(), "dst_type", DT_FLOAT);

  // Move edge to new cast x node
  for (auto& inDataAnchor : addlayernormNodes.castXNode_->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
    auto peerOwnNode = inDataAnchor->GetOwnerNode();
    if (peerOwnNode == addlayernormNodes.layernormNode_) {
      continue;
    }
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(addlayernormNodes.castXNode_->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove edge from old cast x node failed."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(newCastXNode->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add edge to new cast x node failed."),
                      return FAILED);
  }
  return SUCCESS;
}

Status AddLayerNormFusionPass::FusionThirdPattern(AddLayerNormThirdPattenNodes &addlayernormNodes,
                                                  AddLayerNormThirdPattenInputs &addlayernormInputs,
                                                  ge::ComputeGraph& graph, Mapping& mapping, vector<ge::NodePtr>& fusionNodes) {
  OP_LOGI(ADDLAYERNORM.c_str(), "Begin to fuse AddLayerNorm ThirdPattern");
  Relations inRelas, outRelas;
  FusionTurbo turboInstance(graph);
  DataType inputX1Dtype = GetNodeIndexDataType(addlayernormInputs.x1Input_);
  bool isNeedAddCast = CheckThirdPatternNeedAddCast(addlayernormNodes);

  std::vector<ge::NodePtr> preFusionNodes;
  for (auto& node : GetNodesFromMapping(mapping)) {
    preFusionNodes.push_back(node);
  }

  // 1. Add addaddlayernorm node
  auto newAddaddlayernormNode = turboInstance.AddNodeOnly(addlayernormNodes.layernormNode_->GetName() + "/" + ADDLAYERNORM, ADDLAYERNORM);
  FUSION_PASS_CHECK(nullptr == newAddaddlayernormNode,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(),
                                                   "Use AddNodeOnly to new addaddlayernorm node failed."),
                    return PARAM_INVALID);
  BiasAddLayerNormInputDesc addaddlayernormInputDesc = {
    .x1Desc_ = GetNodeIndexDesc(addlayernormInputs.x1Input_),
    .x2Desc_ = GetNodeIndexDesc(addlayernormInputs.x2Input_),
    .gammaDesc_ = GetNodeIndexDesc(addlayernormInputs.gammaInput_),
    .betaDesc_ = GetNodeIndexDesc(addlayernormInputs.betaInput_),
    .biasDesc_ = GetNodeIndexDesc(addlayernormInputs.biasInput_)};
  Status updateDescRes = UpdateAddAddLayerNormDesc(newAddaddlayernormNode, addlayernormNodes.layernormNode_,
                                                   addaddlayernormInputDesc,
                                                   inputX1Dtype, inputX1Dtype);
  FUSION_PASS_CHECK(updateDescRes != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(),
                                                   "Failed to update desc for new addaddlayernorm node."),
                    return FAILED);
  // Copy attr
  Operator opLayernorm = ge::OpDescUtils::CreateOperatorFromNode(addlayernormNodes.layernormNode_);
  float epsilon;
  opLayernorm.GetAttr("epsilon", epsilon);
  ge::AttrUtils::SetFloat(newAddaddlayernormNode->GetOpDesc(), "epsilon", epsilon);
  ge::AttrUtils::SetBool(newAddaddlayernormNode->GetOpDesc(), "additional_output", true);
  fusionNodes.push_back(newAddaddlayernormNode);
  OP_LOGI(FUSED_OP_TYPE.c_str(), "Update AddAddLayerNorm desc success.");

  // 2. Add new cast node and move cast x out edge to new cast.
  ge::NodePtr newCastXNode;
  if (isNeedAddCast) {
    Status castRes = FusionThirdPatternAddCastNode(addlayernormNodes, addlayernormInputs,
                                                   newCastXNode, newAddaddlayernormNode, graph);
    FUSION_PASS_CHECK(
        castRes != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Failed to add cast node and move out edge to new cast node."),
        return castRes);
    fusionNodes.push_back(newCastXNode);
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Add new cast node and move out edge to new cast node success.");
  }

  // 3. Fuse addaddlayernorm
  inRelas = {
    {0, addlayernormInputs.x1Input_},     // x1
    {1, addlayernormInputs.x2Input_},     // x2
    {2, addlayernormInputs.gammaInput_},  // gamma
    {3, addlayernormInputs.betaInput_},   // beta
    {4, addlayernormInputs.biasInput_},   // bias
  };
  outRelas = {
    {0, {addlayernormNodes.castYNode_, 0, PEER}},      // link y
    {1, {addlayernormNodes.layernormNode_, 1, PEER}},  // link mean
    {2, {addlayernormNodes.layernormNode_, 2, PEER}},  // link rstd
    {3, {addlayernormNodes.addX1X2Node_, 0, PEER}},    // link x
  };

  Status fusionRes = turboInstance.MultiInOne(newAddaddlayernormNode, inRelas, outRelas, preFusionNodes, true);
  FUSION_PASS_CHECK(
      fusionRes != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Failed to fuse addaddlayernorm."),
      return FAILED);
  OP_LOGI(FUSED_OP_TYPE.c_str(), "Fuse AddAddLayerNorm success.");

  // 4. Add x out cast in edge
  if (isNeedAddCast) {
    FUSION_PASS_CHECK(
      ge::GraphUtils::AddEdge(newAddaddlayernormNode->GetOutDataAnchor(3), newCastXNode->GetInDataAnchor(0)) != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                                     newAddaddlayernormNode->GetName().c_str(), newCastXNode->GetName().c_str()),
      return FAILED);
  }

  OP_LOGI(FUSED_OP_TYPE.c_str(), "Fuse Addlayernorm ThirdPattern end.");
  return SUCCESS;
}

Status AddLayerNormFusionPass::UpdateAddLayerNormDesc(ge::NodePtr& add_layer_norm_node, ge::NodePtr& layer_norm_node,
                                                      AddLayerNormInputDesc& add_layer_norm_input_desc,
                                                      DataType data_type) {
  auto add_layernorm_desc = add_layer_norm_node->GetOpDesc();

  // Add input desc for AddLayerNorm
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateInputDesc(0, add_layer_norm_input_desc.x1_desc.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add x1 desc for AddLayerNorm Op is failed!"), return FAILED);
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateInputDesc(1, add_layer_norm_input_desc.x2_desc.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add x2 desc for AddLayerNorm Op is failed!"), return FAILED);
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateInputDesc(2, add_layer_norm_input_desc.gamma_desc.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add gamma desc for AddLayerNorm Op is failed!"), return FAILED);
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateInputDesc(3, add_layer_norm_input_desc.beta_desc.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add beta desc for AddLayerNorm Op is failed!"), return FAILED);

  // add output desc for add_layer_norm
  ge::GeTensorDesc add_layernorm_output0_desc = layer_norm_node->GetOpDesc()->GetOutputDesc(0).Clone();
  add_layernorm_output0_desc.SetDataType(data_type);
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateOutputDesc("y", add_layernorm_output0_desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add output1_desc failed."), return FAILED);

  // TO BE UPDATE: add_layer_norm output Mean/Rstd is always FP32
  ge::GeTensorDesc add_layernorm_output1_desc = layer_norm_node->GetOpDesc()->GetOutputDesc(1).Clone();
  add_layernorm_output1_desc.SetDataType(DT_FLOAT);
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateOutputDesc("mean", add_layernorm_output1_desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add output2_desc failed."), return FAILED);

  ge::GeTensorDesc add_layernorm_output2_desc = layer_norm_node->GetOpDesc()->GetOutputDesc(2).Clone();
  add_layernorm_output2_desc.SetDataType(DT_FLOAT);
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateOutputDesc("rstd", add_layernorm_output2_desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add output3_desc failed."), return FAILED);
  // output x
  ge::GeTensorDesc add_layernorm_output3_desc = layer_norm_node->GetOpDesc()->GetOutputDesc(0).Clone();
  add_layernorm_output3_desc.SetDataType(data_type);
  FUSION_PASS_CHECK(add_layernorm_desc->UpdateOutputDesc("x", add_layernorm_output3_desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add output4_desc failed."), return FAILED);
  return SUCCESS;
}

Status AddLayerNormFusionPass::UpdateAddAddLayerNormDesc(ge::NodePtr& addaddlayernormNode, ge::NodePtr& layernormNode,
                                                         BiasAddLayerNormInputDesc& addaddlayernormInputDesc,
                                                         DataType yDtype, DataType xDtype) {
  auto addaddlayernormDesc = addaddlayernormNode->GetOpDesc();

  // Add input desc for AddLayerNorm
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateInputDesc(0, addaddlayernormInputDesc.x1Desc_.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add x1 desc for AddLayerNorm Op is failed!"), return FAILED);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateInputDesc(1, addaddlayernormInputDesc.x2Desc_.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add x2 desc for AddLayerNorm Op is failed!"), return FAILED);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateInputDesc(2, addaddlayernormInputDesc.gammaDesc_.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add gamma desc for AddLayerNorm Op is failed!"), return FAILED);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateInputDesc(3, addaddlayernormInputDesc.betaDesc_.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add beta desc for AddLayerNorm Op is failed!"), return FAILED);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateInputDesc(4, addaddlayernormInputDesc.biasDesc_.Clone()) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add bias desc for AddLayerNorm Op is failed!"), return FAILED);

  // Add output desc for add_layer_norm
  ge::GeTensorDesc addLayernormOutput0Desc = layernormNode->GetOpDesc()->GetOutputDesc(0).Clone();
  addLayernormOutput0Desc.SetDataType(yDtype);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateOutputDesc("y", addLayernormOutput0Desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add output1_desc failed."), return FAILED);

  // Add_layer_norm output Mean/Rstd is always FP32
  ge::GeTensorDesc addLayernormOutput1Desc = layernormNode->GetOpDesc()->GetOutputDesc(1).Clone();
  addLayernormOutput1Desc.SetDataType(DT_FLOAT);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateOutputDesc("mean", addLayernormOutput1Desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add output2_desc failed."), return FAILED);

  ge::GeTensorDesc addLayernormOutput2Desc = layernormNode->GetOpDesc()->GetOutputDesc(2).Clone();
  addLayernormOutput2Desc.SetDataType(DT_FLOAT);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateOutputDesc("rstd", addLayernormOutput2Desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add output3_desc failed."), return FAILED);
  // Output x
  ge::GeTensorDesc addLayernormOutput3Desc = layernormNode->GetOpDesc()->GetOutputDesc(0).Clone();
  addLayernormOutput3Desc.SetDataType(xDtype);
  FUSION_PASS_CHECK(addaddlayernormDesc->UpdateOutputDesc("x", addLayernormOutput3Desc) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add output4_desc failed."), return FAILED);
  return SUCCESS;
}

Status AddLayerNormFusionPass::InsertFill(ge::ComputeGraph& graph, ge::NodePtr& lnv4_node,
                                          ge::NodePtr& normlize_shape_node, ge::NodePtr& fill_node,
                                          const std::string& input_name, ge::DataType fill_dtype) {
  OP_LOGI(FUSED_OP_TYPE.c_str(), "begin to do InsertFillForBetaGamma with optional %s.", input_name.c_str());
  float fill_value = input_name == "gamma" ? 1.0 : 0.0;
  const int32_t input_idx = input_name == "gamma" ? LNV4_GAMMA_INPUT_IDX : LNV4_BETA_INPUT_IDX;
  ge::GeTensorDesc const_value_tensor_desc = ge::GeTensorDesc(GeShape(), ge::FORMAT_ND, fill_dtype);
  // add fill to lnv4
  ge::OpDescPtr fill_desc_ptr = nullptr;
  FUSION_PASS_MAKE_SHARED(
      (fill_desc_ptr = std::make_shared<ge::OpDesc>(lnv4_node->GetName() + "_Fill_" + input_name, "Fill")),
      return FAILED);
  fill_desc_ptr->AddInputDesc("dims", normlize_shape_node->GetOpDesc()->GetOutputDesc(0));
  fill_desc_ptr->AddInputDesc("value", const_value_tensor_desc);
  fill_desc_ptr->AddOutputDesc("y", normlize_shape_node->GetOpDesc()->GetOutputDesc(0));
  fill_node = graph.AddNode(fill_desc_ptr);
  // connect Shape -> Fill
  FUSION_PASS_CHECK(
      ge::GraphUtils::AddEdge(normlize_shape_node->GetOutDataAnchor(0), fill_node->GetInDataAnchor(0)) != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add lnv4 to shape edge failed."), return FAILED);
  // add value const to Fill
  ge::OpDescPtr const_value_op_desc = nullptr;
  FUSION_PASS_MAKE_SHARED(const_value_op_desc = std::make_shared<ge::OpDesc>(
                              lnv4_node->GetName() + "_FillCONST_" + input_name, "Const"),
                          return FAILED);
  const_value_op_desc->AddOutputDesc("y", const_value_tensor_desc);
  ge::GeTensorPtr const_value_tensor_ptr = nullptr;
  size_t fill_value_size = fill_dtype == DT_FLOAT ? sizeof(float) : sizeof(int16_t);
  FUSION_PASS_MAKE_SHARED((const_value_tensor_ptr = std::make_shared<ge::GeTensor>(
                               const_value_tensor_desc, reinterpret_cast<uint8_t*>(&fill_value), fill_value_size)),
                          return FAILED);
  AttrUtils::SetTensor(const_value_op_desc, ge::ATTR_NAME_WEIGHTS, const_value_tensor_ptr);
  ge::NodePtr const_value_node = graph.AddNode(const_value_op_desc);
  FUSION_PASS_CHECK(
      ge::GraphUtils::AddEdge(const_value_node->GetOutDataAnchor(0), fill_node->GetInDataAnchor(1)) != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add lnv4 to shape edge failed."), return FAILED);

  // do infershape
  FUSION_PASS_CHECK(NodeUtilsEx::InferShapeAndType(fill_node) != ge::GRAPH_SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Failed to infer shape for %s.",
                                                   fill_node->GetName().c_str()),
                    return FAILED);
  // connect Fill -> LNV4
  FUSION_PASS_CHECK(
      ge::GraphUtils::AddEdge(fill_node->GetOutDataAnchor(0), lnv4_node->GetInDataAnchor(input_idx)) != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add lnv4 to shape edge failed."), return FAILED);
  lnv4_node->GetOpDesc()->UpdateInputDesc(input_idx, fill_desc_ptr->GetOutputDesc(0));

  OP_LOGI(FUSED_OP_TYPE.c_str(), "end to do InsertFillForBetaGamma with optional %s.", input_name.c_str());
  return SUCCESS;
}

Status AddLayerNormFusionPass::InsertFillForLNV4BetaGamma(ge::ComputeGraph& graph, ge::NodePtr& lnv4_node,
                                                          std::vector<ge::NodePtr>& fusionNodes) {
  if (!is_lnv4) {
    return SUCCESS;
  }
  ge::OpDescPtr layer_norm_v4_desc = lnv4_node->GetOpDesc();
  FUSION_PASS_CHECK(layer_norm_v4_desc == nullptr, OP_LOGE(FUSED_OP_TYPE, "The LayerNormV4 get opdesc failed."),
                    return FAILED);
  // check optional input
  ge::InDataAnchorPtr gamma_in_anchor = lnv4_node->GetInDataAnchor(LNV4_GAMMA_INPUT_IDX);
  ge::OutDataAnchorPtr gamma_peer_out_anchor = gamma_in_anchor->GetPeerOutAnchor();
  bool is_need_gamma = gamma_peer_out_anchor == nullptr;

  ge::InDataAnchorPtr beta_in_anchor = lnv4_node->GetInDataAnchor(LNV4_BETA_INPUT_IDX);
  ge::OutDataAnchorPtr beta_peer_out_anchor = beta_in_anchor->GetPeerOutAnchor();
  bool is_need_beta = beta_peer_out_anchor == nullptr;
  OP_LOGI(FUSED_OP_TYPE.c_str(), "optional flag: beta[%d] gamma[%d].", is_need_beta, is_need_gamma);
  bool is_need_x_shape = is_need_gamma || is_need_beta;
  FUSION_PASS_CHECK(!is_need_x_shape, OP_LOGI(FUSED_OP_TYPE, "no need to insert Fill for beta or gamma."),
                    return SUCCESS;);
  // gen shape of x
  ge::NodePtr normlize_shape_node =
      lnv4_node->GetInDataAnchor(LNV4_NORM_SHAPE_INPUT_IDX)->GetPeerOutAnchor()->GetOwnerNode();
  FUSION_PASS_CHECK(normlize_shape_node == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Get normalized_shape node failed."),
                    return FAILED);
  ge::DataType fill_dtype = DT_FLOAT;
  // add fill node for gamma
  if (is_need_gamma) {
    if (!is_need_beta) {
      fill_dtype = lnv4_node->GetOpDesc()->GetInputDesc(LNV4_BETA_INPUT_IDX).GetDataType();
    }
    ori_lnv4_gamma_desc = lnv4_node->GetOpDesc()->GetInputDesc(LNV4_GAMMA_INPUT_IDX);
    ge::NodePtr fill_gamma_node = nullptr;
    FUSION_PASS_CHECK(
        InsertFill(graph, lnv4_node, normlize_shape_node, fill_gamma_node, "gamma", fill_dtype) != SUCCESS ||
                   fill_gamma_node == nullptr,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add lnv4 to shape edge failed."), return FAILED);
    saved_gamma_fill = fill_gamma_node;
    fusionNodes.emplace_back(fill_gamma_node);
  }
  if (is_need_beta) {
    if (!is_need_gamma) {
      fill_dtype = lnv4_node->GetOpDesc()->GetInputDesc(LNV4_GAMMA_INPUT_IDX).GetDataType();
    }
    ori_lnv4_beta_desc = lnv4_node->GetOpDesc()->GetInputDesc(LNV4_BETA_INPUT_IDX);
    ge::NodePtr fill_beta_node = nullptr;
    FUSION_PASS_CHECK(
        InsertFill(graph, lnv4_node, normlize_shape_node, fill_beta_node, "beta", fill_dtype) != SUCCESS ||
                   fill_beta_node == nullptr,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add lnv4 to shape edge failed."), return FAILED);
    saved_beta_fill = fill_beta_node;
    fusionNodes.emplace_back(fill_beta_node);
  }

  return SUCCESS;
}

Status AddLayerNormFusionPass::RemoveFillForLNV4BetaGamma(FusionTurbo& turbo_instance, ge::NodePtr& lnv4_node) {
  if (!is_lnv4) {
    return SUCCESS;
  }
  if (saved_beta_fill != nullptr) {
    FUSION_PASS_CHECK(
      turbo_instance.RemoveNodeOnly(saved_beta_fill) == FAILED,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove beta_fill failed."), return FAILED);
    lnv4_node->GetOpDesc()->UpdateInputDesc(LNV4_BETA_INPUT_IDX, ori_lnv4_beta_desc);
  }
  if (saved_gamma_fill != nullptr) {
    FUSION_PASS_CHECK(
      turbo_instance.RemoveNodeOnly(saved_gamma_fill) == FAILED,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove gamma_fill failed."), return FAILED);
    lnv4_node->GetOpDesc()->UpdateInputDesc(LNV4_GAMMA_INPUT_IDX, ori_lnv4_gamma_desc);
  }
  return SUCCESS;
}

Status AddLayerNormFusionPass::IsNodeUnknownShape(ge::NodePtr& single_node) {
  bool unknown_shape = false;
  if (ge::NodeUtils::GetNodeUnknownShapeStatus(*(single_node.get()), unknown_shape) == ge::GRAPH_SUCCESS &&
      unknown_shape) {
    OP_LOGI(single_node->GetOpDesc()->GetType().c_str(), "this node is dynamic node, will not be changed.");
    return NOT_CHANGED;
  }
  return SUCCESS;
}

Status AddLayerNormFusionPass::GetLNV4BeginNormAxis(const ge::NodePtr& lnv4_node, int& begin_norm_axis) {
  ge::GeShape input_x_shape = lnv4_node->GetOpDesc()->MutableInputDesc(0)->GetOriginShape();
  const int32_t input_rank = input_x_shape.GetDimNum();
  ge::GeShape input_norm_shape = lnv4_node->GetOpDesc()->MutableInputDesc(LNV4_NORM_SHAPE_INPUT_IDX)->GetOriginShape();
  const int32_t norm_dim = input_norm_shape.GetDimNum() == 0 ? 1 : input_norm_shape.GetDim(0);
  FUSION_PASS_CHECK(norm_dim <= 0,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "normalized_shape can not be -1, but got %s!",
                                                   input_norm_shape.ToString().c_str()),
                    return NOT_CHANGED);
  begin_norm_axis = input_rank - norm_dim;
  return SUCCESS;
}

Status AddLayerNormFusionPass::FusionInner(ge::ComputeGraph& graph, Mapping& mapping,
                                           vector<ge::NodePtr>& fusionNodes) {
  std::string graphRunMode;
  ge::GetContext().GetOption("ge.graphRunMode", graphRunMode);
  const int32_t base = 10;
  bool isTrainMode = static_cast<GraphRunMode>(std::strtol(graphRunMode.c_str(), nullptr, base)) == TRAIN;
  if (isTrainMode) {
    OP_LOGI(ADDLAYERNORM.c_str(), "AddLayerNormFusionPass is train mode");
  } else {
    OP_LOGI(ADDLAYERNORM.c_str(), "AddLayerNormFusionPass is not train mode");
  }

  std::string precision_mode;
  ge::GetContext().GetOption(ge::PRECISION_MODE, precision_mode);
  OP_LOGI(ADDLAYERNORM.c_str(), "precision reduce mode: %s", precision_mode.c_str());
  bool is_allow_mix_precision = false;
  if ((precision_mode == ALLOW_MIX_PRECISION) || (precision_mode == ALLOW_MIX_PRECISION_FP16)) {
    is_allow_mix_precision = true;
  }

  if (!IsSupportBf16()) {
    OP_LOGI(ADDLAYERNORM.c_str(), "AddLayerNormFusionPass is not supported");
    return NOT_CHANGED;
  }
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  FUSION_PASS_CHECK(
      PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(ADDLAYERNORM.c_str(), "Get platform_info failed."), return false);
  const string soc = optional_info.soc_version;
  bool isPlatform910_93 = platform_info.str_info.short_soc_version == "Ascend910_93";
  OP_LOGI(ADDLAYERNORM.c_str(), "Platform short soc: %s", platform_info.str_info.short_soc_version.c_str());

  // get layer_norm node
  ge::NodePtr layer_norm_node = GetNodeFromMapping(PATTERN_LAYERNORM, mapping);
  is_lnv4 = layer_norm_node->GetType() == "LayerNormV4";
  FUSION_PASS_CHECK(layer_norm_node == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "layer_norm_node is null, fusion failed."),
                    return PARAM_INVALID);
  FUSION_PASS_CHECK((!IsRegBase() && is_lnv4),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Only regbase arch support Fusion Add and LayerNormV4."),
                    return NOT_CHANGED);
  FUSION_PASS_CHECK(InsertFillForLNV4BetaGamma(graph, layer_norm_node, fusionNodes) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "do InsertFillForLNV4BetaGamma failed."),
                    return FAILED);
  AddLayerNormThirdPattenNodes thirdPattenNodes;
  AddLayerNormThirdPattenInputs thirdPattenInputs;
  if ((isPlatform910_93 || IsRegBase()) && CheckThirdPattern(thirdPattenNodes, thirdPattenInputs, mapping)) {
    FUSION_PASS_CHECK(isTrainMode && !CheckIsLayerNormV3(thirdPattenNodes) && !is_lnv4,
                      OP_LOGW(FUSED_OP_TYPE.c_str(), "Only Fusion AddLayerNormV3 when graphRunMode is true."),
                      return NOT_CHANGED);
    return FusionThirdPattern(thirdPattenNodes, thirdPattenInputs, graph, mapping, fusionNodes);
  }

  // get all nodes
  ge::NodePtr add_node = GetNodeFromMapping(PATTERN_ADD, mapping);
  FUSION_PASS_CHECK(add_node == nullptr,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add_node is null, fusion failed."),
                    return PARAM_INVALID);
  ge::NodePtr cast_node_x = GetNodeFromMapping(PATTERN_CAST0, mapping);
  // judge if add node is replaced by addlayernorm
  ge::NodePtr layer_norm_input_0 = layer_norm_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
  FUSION_PASS_CHECK(layer_norm_input_0->GetType() == "AddLayerNorm",
                    OP_LOGI(FUSED_OP_TYPE.c_str(), "Add node is replaced by AddLayerNorm!"), return NOT_CHANGED);
  auto layernorm_input1_node = FusionTurbo::GetPeerOutNode(layer_norm_node, 1 + int32_t(is_lnv4));    // LayerNorm gamma
  auto layernorm_input2_node = FusionTurbo::GetPeerOutNode(layer_norm_node, 2 + int32_t(is_lnv4));    // LayerNorm beta
  FUSION_PASS_CHECK(layernorm_input1_node == nullptr,
                    OP_LOGD(FUSED_OP_TYPE, "LayerNorm input1 node is null, please check. return PARAM_INVALID"),
                    return PARAM_INVALID);
  FUSION_PASS_CHECK(layernorm_input2_node == nullptr,
                    OP_LOGD(FUSED_OP_TYPE, "LayerNorm input2 node is null, please check. return PARAM_INVALID"),
                    return PARAM_INVALID);
  bool isBetagammaCast = CheckBetaGammaInputCast(layernorm_input1_node, layernorm_input2_node);
  if (isBetagammaCast &&
      (layernorm_input1_node->GetOutDataAnchor(0)->GetPeerAnchorsSize() > 1) &&
      (layernorm_input2_node->GetOutDataAnchor(0)->GetPeerAnchorsSize() > 1)) {
    OP_LOGI(ADDLAYERNORM.c_str(), "Beta gamma Cast must be single out.");
    isBetagammaCast = false;
  }

  auto add_input0_node = FusionTurbo::GetPeerOutNode(add_node, 0);
  auto add_input1_node = FusionTurbo::GetPeerOutNode(add_node, 1);
  FUSION_PASS_CHECK(add_input0_node == nullptr,
                    OP_LOGD(FUSED_OP_TYPE, "Add input0 node is null, please check. return PARAM_INVALID"),
                    return PARAM_INVALID);
  FUSION_PASS_CHECK(add_input1_node == nullptr,
                    OP_LOGD(FUSED_OP_TYPE, "Add input1 node is null, please check. return PARAM_INVALID"),
                    return PARAM_INVALID);
  if (is_lnv4) {
    FUSION_PASS_CHECK(IsNodeUnknownShape(add_input0_node) == NOT_CHANGED,
                      OP_LOGD(FUSED_OP_TYPE, "Add input0 node is dynamic, return not change."),
                      return NOT_CHANGED);
    FUSION_PASS_CHECK(IsNodeUnknownShape(add_input1_node) == NOT_CHANGED,
                      OP_LOGD(FUSED_OP_TYPE, "Add input1 node is dynamic, return not change."),
                      return NOT_CHANGED);
  }
  bool isAddInput0Cast = CheckNodeType(add_input0_node, CAST);
  bool isAddInput1Cast = CheckNodeType(add_input1_node, CAST);
  OP_LOGD(ADDLAYERNORM.c_str(), "Is x1 with cast node before: %u", isAddInput0Cast);
  OP_LOGD(ADDLAYERNORM.c_str(), "Is x2 with cast node before: %u", isAddInput1Cast);
  if (isAddInput0Cast && isAddInput1Cast) {
    OP_LOGI(ADDLAYERNORM.c_str(), "Not support x1 and x2 both cast.");
    isAddInput0Cast = false;
    isAddInput1Cast = false;
  }
  if ((isAddInput0Cast && add_input0_node->GetOutDataAnchor(0)->GetPeerAnchorsSize() > 1) ||
      (isAddInput1Cast && add_input1_node->GetOutDataAnchor(0)->GetPeerAnchorsSize() > 1)) {
    OP_LOGI(ADDLAYERNORM.c_str(), "X1 X2 Cast must be single out.");
    isAddInput0Cast = false;
    isAddInput1Cast = false;
  }
  if ((DT_FLOAT16 == add_input0_node->GetOpDesc()->GetInputDesc(0).GetDataType() ||
       DT_FLOAT16 == add_input1_node->GetOpDesc()->GetInputDesc(0).GetDataType()) &&
       isTrainMode) {
    OP_LOGI(ADDLAYERNORM.c_str(), "Not support fp16 in train mode");
    return NOT_CHANGED;
  }

  if (cast_node_x != nullptr && cast_node_x->GetOutDataAnchor(0)->GetPeerAnchorsSize() > 1) {
    OP_LOGI(ADDLAYERNORM.c_str(), "Cast must be single out, not change");
    return NOT_CHANGED;
  }

  auto add_out_count = add_node->GetOutDataAnchor(0)->GetPeerAnchorsSize();
  bool enable_x_out = add_out_count != 1;

  if (!enable_x_out) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Mix input data type only support x out stage currently.");
    isAddInput0Cast = false;
    isAddInput1Cast = false;
    isBetagammaCast = false;
  }

  if (!is_allow_mix_precision) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Mix input beta/gamma only support precision mode equal allow_mix_precision.");
    isBetagammaCast = false;
  }

  // check input and attr
  auto& add_input0_desc = add_node->GetOpDesc()->GetInputDesc(0);
  auto& add_input1_desc = add_node->GetOpDesc()->GetInputDesc(1);
  // only support element-wise add
  if (!(add_input0_desc.GetShape() == add_input1_desc.GetShape())) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Input x1 x2 must has same shape, not change");
    return NOT_CHANGED;
  }
  auto add_input0_data_type = add_input0_desc.GetDataType();
  auto add_input1_data_type = add_input1_desc.GetDataType();
  if (add_input0_data_type != DT_FLOAT16 && add_input0_data_type != DT_BF16 && add_input0_data_type != DT_FLOAT) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Only FP16/BF16/FP32 are supported currently, %d not supported, not change", add_input0_data_type);
    return NOT_CHANGED;
  }

  if (((add_input0_data_type != DT_FLOAT) && isAddInput1Cast) ||
      ((add_input1_data_type != DT_FLOAT) && isAddInput0Cast)) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "If add node have cast before, only support fp32 add.");
    isAddInput0Cast = false;
    isAddInput1Cast = false;
  }

  if ((add_input0_desc.GetDataType() == DT_FLOAT16 || add_input1_desc.GetDataType() == DT_FLOAT16) && isTrainMode) {
    OP_LOGI(ADDLAYERNORM.c_str(), "Not support fp16 in train mode");
    return NOT_CHANGED;
  }

  if (add_input0_data_type != add_input1_data_type) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Input x1 x2 must has same data type,x1:%d x2:%d, not change",
            add_input0_data_type, add_input1_data_type);
    return NOT_CHANGED;
  }

  if (!isAddInput0Cast && !isAddInput1Cast && (DT_FLOAT == add_input0_data_type)) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Not support all fp32 input when x1/x2 have same data type, not change");
    return NOT_CHANGED;
  }

  auto& layernorm_input0_desc = layer_norm_node->GetOpDesc()->GetInputDesc(0);    // X
  auto& layernorm_input1_desc = layer_norm_node->GetOpDesc()->GetInputDesc(1 + size_t(is_lnv4));    // Gamma or Gamma(after cast)
  auto& layernorm_input2_desc = layer_norm_node->GetOpDesc()->GetInputDesc(2 + size_t(is_lnv4));    // Beta or Beta(after cast)
  auto& layernorm_output0_desc = layer_norm_node->GetOpDesc()->GetOutputDesc(0);  // Y
  auto layernorm_input1_data_type = layernorm_input1_desc.GetDataType();
  auto layernorm_input2_data_type = layernorm_input2_desc.GetDataType();
  if (layernorm_input1_data_type != layernorm_input2_data_type) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "LayerNorm gamma beta must has same data type, gamma:%d, beta:%d, not change",
            layernorm_input1_data_type, layernorm_input2_data_type);
    return NOT_CHANGED;
  }

  if (!(layernorm_input1_desc.GetShape() == layernorm_input2_desc.GetShape())) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "The input gamma and beta must has the same shape, not change");
    return NOT_CHANGED;
  }

  ge::GeTensorDesc layernorm_input1_node_desc = layernorm_input1_node->GetOpDesc()->GetInputDesc(0);
  ge::GeTensorDesc layernorm_input2_node_desc = layernorm_input2_node->GetOpDesc()->GetInputDesc(0);
  if (isBetagammaCast && (layernorm_input1_node_desc.GetDataType() != DT_FLOAT)) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Mix beta/gamma input data type only support beta/gamma data type equal fp32 currently.");
    isBetagammaCast = false;
  }

  auto gamma_shape = layernorm_input1_desc.GetShape();
  auto x_shape = layernorm_input0_desc.GetShape();
  if (gamma_shape.GetDimNum() != 1 || gamma_shape.GetDim(0) != x_shape.GetDim(x_shape.GetDimNum() - 1)) {
    OP_LOGI(FUSED_OP_TYPE.c_str(),
            "The input and gamma beta must have only one dim, and this dim should be equal to the last dim of the layernorm, not change");
    return NOT_CHANGED;
  }
  Operator op_layer_norm = ge::OpDescUtils::CreateOperatorFromNode(layer_norm_node);
  int begin_norm_axis;
  if (is_lnv4) {
    FUSION_PASS_CHECK(GetLNV4BeginNormAxis(layer_norm_node, begin_norm_axis) != SUCCESS,
                      OP_LOGD(FUSED_OP_TYPE, "GetLNV4BeginNormAxis return not change."),
                      return NOT_CHANGED);
  } else {
    op_layer_norm.GetAttr("begin_norm_axis", begin_norm_axis);
  }
  if (begin_norm_axis != -1 && begin_norm_axis != ((int)add_input0_desc.GetShape().GetDimNum() - 1)) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Attr begin_norm_axis must be -1 or last axis, not change");
    return NOT_CHANGED;
  }

  ge::GeTensorDesc addlayernormX1Desc = add_input0_desc;
  ge::GeTensorDesc addlayernormX2Desc = add_input1_desc;
  ge::GeTensorDesc addlayernormGammaDesc = layernorm_input1_desc;
  ge::GeTensorDesc addlayernormBetaDesc = layernorm_input2_desc;
  auto data_type = add_input0_data_type;
  if (isAddInput0Cast) {
    addlayernormX1Desc = add_input0_node->GetOpDesc()->GetInputDesc(0);
    data_type = DT_FLOAT;
  }
  if (isAddInput1Cast) {
    addlayernormX2Desc = add_input1_node->GetOpDesc()->GetInputDesc(0);
    data_type = DT_FLOAT;
  }
  if (isBetagammaCast) {
    addlayernormGammaDesc = layernorm_input1_node_desc;
    addlayernormBetaDesc = layernorm_input2_node_desc;
  }

  FusionTurbo turbo_instance(graph);
  auto add_layer_norm_node = turbo_instance.AddNodeOnly(layer_norm_node->GetName() + "/" + ADDLAYERNORM, ADDLAYERNORM);
  AddLayerNormInputDesc addLayerNormInputDesc{addlayernormX1Desc, addlayernormX2Desc,
                                              addlayernormGammaDesc, addlayernormBetaDesc};
  UpdateAddLayerNormDesc(add_layer_norm_node, layer_norm_node,
                         addLayerNormInputDesc,
                         data_type);

  // Copy attr
  float epsilon;
  op_layer_norm.GetAttr("epsilon", epsilon);
  ge::AttrUtils::SetFloat(add_layer_norm_node->GetOpDesc(), "epsilon", epsilon);
  ge::AttrUtils::SetBool(add_layer_norm_node->GetOpDesc(), "additional_output", enable_x_out);
  fusionNodes.push_back(add_layer_norm_node);

  // Connect input edge
  if (isAddInput0Cast) {
    // Connect origin cast:i0 -> add_layer_norm:i0
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_input0_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                              add_layer_norm_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                          add_input0_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                          add_layer_norm_node->GetName().c_str()),
                      return FAILED);
    // Remove --> cast
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_input0_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                 add_input0_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
    // Remove cast --> add:i0
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                 add_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
  } else {
    // Connect origin add:i0 -> add_layer_norm:i0
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                              add_layer_norm_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                          add_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                          add_layer_norm_node->GetName().c_str()),
                      return FAILED);
    // Remove --> add:i0
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                 add_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
  }

  if (isAddInput1Cast) {
    // Connect origin cast:i0 -> add_layer_norm:i1
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_input1_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                              add_layer_norm_node->GetInDataAnchor(1)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                          add_input1_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                          add_layer_norm_node->GetName().c_str()),
                      return FAILED);
    // Remove --> cast
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_input1_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                 add_input1_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
    // Remove cast --> add:i1
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                                 add_node->GetInDataAnchor(1)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
  } else {
    // Connect origin add:i1 -> add_layer_norm:i1
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                              add_layer_norm_node->GetInDataAnchor(1)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                          add_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                          add_layer_norm_node->GetName().c_str()),
                      return FAILED);
    // Remove --> add:i1
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_node->GetInDataAnchor(1)->GetPeerOutAnchor(),
                                                 add_node->GetInDataAnchor(1)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
  }

  bool is_allow_beta_gamma_mix_dtype = (layernorm_input1_data_type == DT_FLOAT) && is_allow_mix_precision && enable_x_out;
  if ((layernorm_input1_data_type == data_type) || is_allow_beta_gamma_mix_dtype) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Beta Gamma type equal X.");
    // Connect origin layer_norm:i1 -> add_layer_norm_node:i2
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                              add_layer_norm_node->GetInDataAnchor(2)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                          layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                          add_layer_norm_node->GetName().c_str()),
                      return FAILED);
    // Remove --> layernorm:i1
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                 layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);

    // Connect origin layer_norm:i2 -> add_layer_norm_node:i3
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                              add_layer_norm_node->GetInDataAnchor(3)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                          layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                          add_layer_norm_node->GetName().c_str()),
                      return FAILED);

    // Remove --> layernorm:i2
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                 layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
  } else {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Beta Gamma type not equal X.");
    if (isBetagammaCast) {
      // Connect origin gamma cast -> add_layer_norm_node:i2
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(layernorm_input1_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                add_layer_norm_node->GetInDataAnchor(2)) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(
                            FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                            layernorm_input1_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                            add_layer_norm_node->GetName().c_str()),
                        return FAILED);
      // Remove --> gamma cast
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layernorm_input1_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                  layernorm_input1_node->GetInDataAnchor(0)) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                        return FAILED);
      // Remove gamma cast --> layernorm:i1
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                  layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                        return FAILED);

      // Connect origin beta cast -> add_layer_norm_node:i3
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(layernorm_input2_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                add_layer_norm_node->GetInDataAnchor(3)) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(
                            FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                            layernorm_input2_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                            add_layer_norm_node->GetName().c_str()),
                        return FAILED);

      // Remove --> beta cast
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layernorm_input2_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                  layernorm_input2_node->GetInDataAnchor(0)) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                    return FAILED);
      // Remove beta cast --> layernorm:i2
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                  layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                        return FAILED);
    } else {
      // Add beta/gamma cast node
      // 1. Create OP Desc for CAST gamma
      std::shared_ptr<ge::OpDesc> gamma_cast_desc = nullptr;
      FUSION_PASS_MAKE_SHARED(
          (gamma_cast_desc = std::make_shared<ge::OpDesc>(layer_norm_node->GetName() + "/Gamma_" + CAST, CAST)),
          return FAILED);
      FUSION_PASS_CHECK(gamma_cast_desc == nullptr,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Cast desc is null, fusion failed."),
                        return PARAM_INVALID);
      // 2. Add input Desc for CAST gamma
      auto cast_input0_desc = layer_norm_node->GetOpDesc()->GetInputDesc(1 + size_t(is_lnv4)).Clone();
      FUSION_PASS_CHECK(gamma_cast_desc->AddInputDesc(0, cast_input0_desc) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add cast input1_desc failed."),
                        return FAILED);
      // 3. Add output Desc for CAST beta
      ge::GeTensorDesc cast_output0_desc = cast_input0_desc.Clone();
      cast_output0_desc.SetDataType(data_type);
      FUSION_PASS_CHECK(gamma_cast_desc->AddOutputDesc("y", cast_output0_desc) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add cast output1_desc failed."),
                        return FAILED);
      // 4. Add node
      ge::NodePtr gamma_cast_node = graph.AddNode(gamma_cast_desc);
      ge::AttrUtils::SetInt(gamma_cast_node->GetOpDesc(), "dst_type", data_type);
      fusionNodes.push_back(gamma_cast_node);

      // Add beta cast node
      // 1. Create OP Desc for CAST gamma
      std::shared_ptr<ge::OpDesc> beta_cast_desc = nullptr;
      FUSION_PASS_MAKE_SHARED(
          (beta_cast_desc = std::make_shared<ge::OpDesc>(layer_norm_node->GetName() + "/Beta_" + CAST, CAST)),
          return FAILED);
      FUSION_PASS_CHECK(beta_cast_desc == nullptr,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Cast desc is null, fusion failed."),
                        return PARAM_INVALID);
      // 2. Add input Desc for CAST gamma/beta
      auto beta_input1_desc = layer_norm_node->GetOpDesc()->GetInputDesc(2 + size_t(is_lnv4)).Clone();
      FUSION_PASS_CHECK(beta_cast_desc->AddInputDesc(0, beta_input1_desc) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add cast input1_desc failed."),
                        return FAILED);
      // 3. Add output Desc for CAST gamma/beta
      ge::GeTensorDesc beta_output1_desc = beta_input1_desc.Clone();
      beta_output1_desc.SetDataType(data_type);
      FUSION_PASS_CHECK(beta_cast_desc->AddOutputDesc("y", beta_output1_desc) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add cast output1_desc failed."),
                        return FAILED);
      // 4. Add node
      ge::NodePtr beta_cast_node = graph.AddNode(beta_cast_desc);
      ge::AttrUtils::SetInt(beta_cast_node->GetOpDesc(), "dst_type", data_type);
      fusionNodes.push_back(beta_cast_node);

      // Connect origin layer_norm:i1 -> gamma_cast:i0
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                gamma_cast_node->GetInDataAnchor(0)) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(
                            FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                            layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                            gamma_cast_node->GetName().c_str()),
                        return FAILED);
      // Remove --> layernorm:i1
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                  layer_norm_node->GetInDataAnchor(1 + size_t(is_lnv4))) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                        return FAILED);
      // Connect origin layer_norm:i2 -> beta_cast:i0
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                beta_cast_node->GetInDataAnchor(0)) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(
                            FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                            layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))->GetPeerOutAnchor()->GetOwnerNode()->GetName().c_str(),
                            beta_cast_node->GetName().c_str()),
                        return FAILED);
      // Remove --> layernorm:i2
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))->GetPeerOutAnchor(),
                                                  layer_norm_node->GetInDataAnchor(2 + size_t(is_lnv4))) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                        return FAILED);
      // Connect origin gamma_cast:o0 -> add_layer_norm_node:i2
      FUSION_PASS_CHECK(
          ge::GraphUtils::AddEdge(gamma_cast_node->GetOutDataAnchor(0), add_layer_norm_node->GetInDataAnchor(2)) !=
              SUCCESS,
          VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                                        gamma_cast_node->GetName().c_str(), add_layer_norm_node->GetName().c_str()),
          return FAILED);
      // Connect origin beta_cast:o0 -> add_layer_norm_node:i3
      FUSION_PASS_CHECK(
          ge::GraphUtils::AddEdge(beta_cast_node->GetOutDataAnchor(0), add_layer_norm_node->GetInDataAnchor(3)) !=
              SUCCESS,
          VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                                        beta_cast_node->GetName().c_str(), add_layer_norm_node->GetName().c_str()),
          return FAILED);
    }
  }
  // Connect output edge

  if (layernorm_output0_desc.GetDataType() == data_type) {
    for (auto& inDataAnchor : layer_norm_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                        return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out data edge failed."),
                        return FAILED);
    }
  } else {
    // Add y cast node
    // 1. Create OP Desc for CAST y
    std::shared_ptr<ge::OpDesc> y_cast_desc = nullptr;
    FUSION_PASS_MAKE_SHARED((y_cast_desc = std::make_shared<ge::OpDesc>(layer_norm_node->GetName() + "/Y_" + CAST, CAST)),
                            return FAILED);
    FUSION_PASS_CHECK(y_cast_desc == nullptr,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Y cast_desc is null, fusion failed."),
                      return PARAM_INVALID);
    // 2. Add input Desc for CAST y
    auto y_cast_input1_desc = layer_norm_node->GetOpDesc()->GetOutputDesc(0).Clone();
    y_cast_input1_desc.SetDataType(data_type);
    FUSION_PASS_CHECK(y_cast_desc->AddInputDesc(0, y_cast_input1_desc) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add y cast input1_desc failed."),
                      return FAILED);
    // 3. Add output Desc for CAST y
    ge::GeTensorDesc y_cast_output1_desc = layer_norm_node->GetOpDesc()->GetOutputDesc(0).Clone();
    FUSION_PASS_CHECK(y_cast_desc->AddOutputDesc("y", y_cast_output1_desc) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add y cast output1_desc failed."),
                      return FAILED);
    // 4. Add node
    ge::NodePtr y_cast_node = graph.AddNode(y_cast_desc);

    ge::AttrUtils::SetInt(y_cast_node->GetOpDesc(), "dst_type", layernorm_output0_desc.GetDataType());
    fusionNodes.push_back(y_cast_node);
    FUSION_PASS_CHECK(
        ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutDataAnchor(0), y_cast_node->GetInDataAnchor(0)) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add edge between node %s. and node %s failed.",
                                       add_layer_norm_node->GetName().c_str(), y_cast_node->GetName().c_str()),
        return FAILED);
    for (auto& inDataAnchor : layer_norm_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                        return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(y_cast_node->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out data edge failed."),
                        return FAILED);
    }
  }

  for (auto& inDataAnchor : layer_norm_node->GetOutDataAnchor(LAYERNORM_MEAN_OUTPUT_IDX)->GetPeerInDataAnchors()) {
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetOutDataAnchor(LAYERNORM_MEAN_OUTPUT_IDX), inDataAnchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutDataAnchor(LAYERNORM_MEAN_OUTPUT_IDX), inDataAnchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out data edge failed."),
                      return FAILED);
  }
  for (auto& inDataAnchor : layer_norm_node->GetOutDataAnchor(LAYERNORM_RSTD_OUTPUT_IDX)->GetPeerInDataAnchors()) {
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetOutDataAnchor(LAYERNORM_RSTD_OUTPUT_IDX), inDataAnchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutDataAnchor(LAYERNORM_RSTD_OUTPUT_IDX), inDataAnchor) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out data edge failed."),
                      return FAILED);
  }

  if (enable_x_out) {
    if (cast_node_x != nullptr) {
      for (InDataAnchorPtr& inDataAnchor : add_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
        if (inDataAnchor->GetOwnerNode() != cast_node_x) {
          FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_node->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                            return FAILED);
          FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutDataAnchor(3), inDataAnchor) != SUCCESS,
                            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out data edge failed."),
                            return FAILED);
          continue;
        }
      }
    } else {
      for (InDataAnchorPtr& inDataAnchor : add_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
        if (inDataAnchor->GetOwnerNode() != layer_norm_node) {
          FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_node->GetOutDataAnchor(0), inDataAnchor) != SUCCESS,
                            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge failed."),
                            return FAILED);
          FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutDataAnchor(3), inDataAnchor) != SUCCESS,
                            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out data edge failed."),
                            return FAILED);
          continue;
        }
      }
    }
  }

  for (auto& peer : add_node->GetInControlAnchor()->GetPeerOutControlAnchors()) {
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(peer, add_node->GetInControlAnchor()) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out ctl edge failed."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(peer, add_layer_norm_node->GetInControlAnchor()) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out ctl edge failed."),
                      return FAILED);
  }

  for (auto& peer : add_node->GetOutControlAnchor()->GetPeerInControlAnchors()) {
    if (peer->GetOwnerNode() != layer_norm_node) {
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_node->GetOutControlAnchor(), peer) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out ctl edge failed."),
                        return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutControlAnchor(), peer) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out ctl edge failed."),
                        return FAILED);
    }
  }

  for (auto& peer : layer_norm_node->GetInControlAnchor()->GetPeerOutControlAnchors()) {
    if (peer->GetOwnerNode() != cast_node_x && peer->GetOwnerNode() != add_node) {
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(peer, layer_norm_node->GetInControlAnchor()) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out ctl edge failed."),
                        return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(peer, add_layer_norm_node->GetInControlAnchor()) != SUCCESS,
                        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out ctl edge failed."),
                        return FAILED);
    }
  }

  for (auto& peer : layer_norm_node->GetOutControlAnchor()->GetPeerInControlAnchors()) {
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(layer_norm_node->GetOutControlAnchor(), peer) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out ctl edge failed."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutControlAnchor(), peer) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out ctl edge failed."),
                      return FAILED);
  }

  if (isAddInput0Cast) {
    for (auto& peer : add_input0_node->GetInControlAnchor()->GetPeerOutControlAnchors()) {
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_input0_node->GetInControlAnchor(), peer) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out ctl edge failed."),
                      return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetInControlAnchor(), peer) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out ctl edge failed."),
                      return FAILED);
    }
  }
  if (isAddInput1Cast) {
    for (auto& peer : add_input1_node->GetOutControlAnchor()->GetPeerInControlAnchors()) {
      FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(add_input1_node->GetOutControlAnchor(), peer) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out ctl edge failed."),
                      return FAILED);
      FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(add_layer_norm_node->GetOutControlAnchor(), peer) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out ctl edge failed."),
                      return FAILED);
    }
  }

  // delete fused nodes
  FUSION_PASS_CHECK(graph.RemoveNode(add_node) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove add_node failed."), return FAILED);
  FUSION_PASS_CHECK(graph.RemoveNode(layer_norm_node) != SUCCESS,
                    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove layer_norm_node failed."),
                    return FAILED);
  if (cast_node_x != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(cast_node_x) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove cast_node_x failed."),
                      return FAILED);
  }
  if (isAddInput0Cast && add_input0_node != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(add_input0_node) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove add input0 cast node failed."),
                      return FAILED);
  }
  if (isAddInput1Cast && add_input1_node != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(add_input1_node) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove add input1 cast node failed."),
                      return FAILED);
  }
  if (isBetagammaCast && layernorm_input1_node != nullptr && layernorm_input2_node != nullptr) {
    FUSION_PASS_CHECK(graph.RemoveNode(layernorm_input1_node) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove gamma cast node failed."),
                      return FAILED);
    FUSION_PASS_CHECK(graph.RemoveNode(layernorm_input2_node) != SUCCESS,
                  VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove beta cast node failed."),
                  return FAILED);
  }

  if (isAddInput0Cast || isAddInput1Cast) {
    OP_LOGI(FUSED_OP_TYPE.c_str(), "AddAddLayernorm not support x1 x2 different data type, just return.");
    return SUCCESS;
  }

  // ===== begin Add+Add+LayerNorm Fusion Code =====
  // add_layer_norm_node
  // op_desc
  auto add_layer_norm_input_0 = FusionTurbo::GetPeerOutNode(add_layer_norm_node, 0);
  auto add_layer_norm_input1_node = FusionTurbo::GetPeerOutNode(add_layer_norm_node, 1);
  FUSION_PASS_CHECK(add_layer_norm_input_0 == nullptr, OP_LOGW(FUSED_OP_TYPE, "add_layer_norm_input_0 is null, please check. return SUCCESS"), return SUCCESS);
  FUSION_PASS_CHECK(add_layer_norm_input1_node == nullptr, OP_LOGW(FUSED_OP_TYPE, "add_layer_norm_input1_node is null, please check. return SUCCESS"), return SUCCESS);
  bool input0Bias = CheckBiasAddInput(add_layer_norm_input_0);
  bool input1Bias = CheckBiasAddInput(add_layer_norm_input1_node);
  FUSION_PASS_CHECK(!(input0Bias ^ input1Bias), OP_LOGW(FUSED_OP_TYPE, "No inputs of AddLayerNorm are x3, return SUCCESS"), return SUCCESS);
  ge::NodePtr bias_add_node = (input1Bias) ? add_layer_norm_input1_node : add_layer_norm_input_0;
  int addLayerNormNormalInputIdx = (input1Bias) ? 0 : 1;
  int addLayerNormBiasInputIdx = 1 - addLayerNormNormalInputIdx;
  OP_LOGD(FUSED_OP_TYPE.c_str(), "AddLayerNorm bias idx: %d, normal idx: %d.", addLayerNormBiasInputIdx, addLayerNormNormalInputIdx);

  std::vector<ge::NodePtr> old_nodes;
  ge::NodePtr reshape_node = nullptr;
  if (bias_add_node->GetType() == RESHAPE) {
    ge::NodePtr bias_add_upper_node = FusionTurbo::GetPeerOutNode(bias_add_node, 0);
    FUSION_PASS_CHECK(bias_add_upper_node == nullptr, OP_LOGW(FUSED_OP_TYPE, "reshape upper node is null, please check. return SUCCESS"), return SUCCESS);
    FUSION_PASS_CHECK(bias_add_upper_node->GetType() != ADD, OP_LOGW(FUSED_OP_TYPE, "reshape upper node is not ADD, please check. return SUCCESS"), return SUCCESS);
    // check output num
    auto bias_add_upper_node_outs = FusionTurbo::GetPeerInNodes(bias_add_upper_node, 0);
    FUSION_PASS_CHECK(bias_add_upper_node_outs.size() != 1,
                      OP_LOGW(FUSED_OP_TYPE.c_str(), "reshape upper node have more than 1 out nodes, not BiasADD."),
                      return SUCCESS);
    reshape_node = bias_add_node;
    bias_add_node = bias_add_upper_node;
  }
  old_nodes.push_back(bias_add_node);

  size_t x1_final_dim, x2_final_dim, x3_final_dim;
  size_t x1_dim_num, x2_dim_num, x3_dim_num;
  FUSION_PASS_CHECK(!GetFinalDimFromNode(add_layer_norm_node, addLayerNormNormalInputIdx, x1_final_dim, x1_dim_num),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Get Final Dim of add_layer_norm_node[0] failed"),
                    return SUCCESS);
  FUSION_PASS_CHECK(!GetFinalDimFromNode(bias_add_node, 0, x2_final_dim, x2_dim_num),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Get Final Dim of bias_add_node[0] failed"),
                    return SUCCESS);
  FUSION_PASS_CHECK(!GetFinalDimFromNode(bias_add_node, 1, x3_final_dim, x3_dim_num),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Get Final Dim of bias_add_node[1] failed"),
                    return SUCCESS);
  OP_LOGD(FUSED_OP_TYPE.c_str(), "x1[-1]=%zu, x2[-1]=%zu, x3[-1]=%zu", x1_final_dim, x2_final_dim, x3_final_dim);
  OP_LOGD(FUSED_OP_TYPE.c_str(), "x1 dim num =%zu, x2 dim num=%zu, x3 dim num=%zu", x1_dim_num, x2_dim_num, x3_dim_num);
  FUSION_PASS_CHECK((x1_final_dim != x2_final_dim) && (x1_final_dim != x3_final_dim),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "x1, x2, x3 Final Bias not equal, exit."),
                    return SUCCESS);
  FUSION_PASS_CHECK(is_lnv4 && (x1_dim_num < x2_dim_num || x1_dim_num < x3_dim_num),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "x1_dim_num must be not less than x2_dim_num and x3_dim_num, exit."),
                    return SUCCESS);
  /*
    dyn_x2	dyn_x3
    F	      F		      compare size with last dim
    F	      T		      x2
    T	      F		      x3
    T	      T		      NOT_CHANGED
  */

  int normal_idx, boardcast_idx;
  size_t size_x2, size_x3;

  bool dyn_x2 = IsDynamicShape(bias_add_node, 0, size_x2);
  bool dyn_x3 = IsDynamicShape(bias_add_node, 1, size_x3);

  FUSION_PASS_CHECK((dyn_x2 && dyn_x3),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Both inputs of bias add get dynamic shape, cannot determine which one should be boardcast. Return SUCCESS. "),
                    return SUCCESS);

  if ( (!dyn_x2) && (!dyn_x3) ) {
    boardcast_idx = (size_x3 == x3_final_dim) ? 1 : 0;
  } else {
    FUSION_PASS_CHECK((is_lnv4 && (dyn_x2 || dyn_x3)),
                      OP_LOGW(FUSED_OP_TYPE.c_str(), "bias has dynamic inputs, return SUCCESS."),
                      return SUCCESS);
    boardcast_idx = (dyn_x2) ? 1 : 0;
  }
  normal_idx = 1 - boardcast_idx;

  auto& bias_add_node_bc_desc = bias_add_node->GetOpDesc()->GetInputDesc(boardcast_idx);
  auto new_add_layer_norm_node =
      turbo_instance.AddNodeOnly(layer_norm_node->GetName() + "/" + ADDLAYERNORM, ADDLAYERNORM);
  UpdateAddLayerNormDesc(new_add_layer_norm_node, layer_norm_node,
                         addLayerNormInputDesc,
                         data_type);
  FUSION_PASS_CHECK(
      new_add_layer_norm_node->GetOpDesc()->UpdateInputDesc("bias", bias_add_node_bc_desc.Clone()) != SUCCESS,
      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add Optional Input Failed. Return SUCCESS. "),
      return FAILED);
  op_layer_norm.GetAttr("epsilon", epsilon);
  ge::AttrUtils::SetFloat(new_add_layer_norm_node->GetOpDesc(), "epsilon", epsilon);
  ge::AttrUtils::SetBool(new_add_layer_norm_node->GetOpDesc(), "additional_output", enable_x_out);
  old_nodes.push_back(add_layer_norm_node);

  if (reshape_node != nullptr) {
    // Remove BiasAdd output -> Reshape
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(reshape_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                                 reshape_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove reshape input edge failed."),
                      return FAILED);
    // Add BiasAdd Normal Input Peer  -> Reshape
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(bias_add_node->GetInDataAnchor(normal_idx)->GetPeerOutAnchor(),
                                              reshape_node->GetInDataAnchor(0)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(),
                                                     "Connect BiasAdd normal input peer to reshape edge failed."),
                      return FAILED);
    // Remove BiasAdd Normal Input Peer -> BiasAdd Normal Input
    FUSION_PASS_CHECK(
        ge::GraphUtils::RemoveEdge(bias_add_node->GetInDataAnchor(normal_idx)->GetPeerOutAnchor(),
                                   bias_add_node->GetInDataAnchor(normal_idx)) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove bias_add_node normal input edge failed."),
        return FAILED);

    Relations add_add_layernorm_input_relations = {
        {0, {add_layer_norm_node, 0, PEER}},        // x1
        {1, {add_layer_norm_node, 1, PEER}},        // x2
        {2, {add_layer_norm_node, 2, PEER}},        // gamma
        {3, {add_layer_norm_node, 3, PEER}},        // beta
        {4, {bias_add_node, boardcast_idx, PEER}},  // x3
    };
    Relations add_add_layernorm_output_relations = {
        {0, {add_layer_norm_node, 0, PEER}},  // y
        {1, {add_layer_norm_node, 1, PEER}},  // mean
        {2, {add_layer_norm_node, 2, PEER}},  // rstd
        {3, {add_layer_norm_node, 3, PEER}},  // x1 + x2 + x3
    };

    Status grad_ret = turbo_instance.MultiInOne(new_add_layer_norm_node, add_add_layernorm_input_relations,
                                                add_add_layernorm_output_relations, old_nodes, true);
    FUSION_PASS_CHECK(grad_ret != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE, "failed to fuse new_add_layer_norm_node ."),
                      return FAILED);
  } else {
    Relations add_add_layernorm_input_relations = {
        {0, {add_layer_norm_node, addLayerNormNormalInputIdx, PEER}},       // x1
        {1, {bias_add_node, normal_idx, PEER}},                             // x2
        {2, {add_layer_norm_node, 2, PEER}},                                // gamma
        {3, {add_layer_norm_node, 3, PEER}},                                // beta
        {4, {bias_add_node, boardcast_idx, PEER}},                          // x3
    };
    Relations add_add_layernorm_output_relations = {
        {0, {add_layer_norm_node, 0, PEER}},  // y
        {1, {add_layer_norm_node, 1, PEER}},  // mean
        {2, {add_layer_norm_node, 2, PEER}},  // rstd
        {3, {add_layer_norm_node, 3, PEER}},  // x1 + x2 + x3
    };

    Status grad_ret = turbo_instance.MultiInOne(new_add_layer_norm_node, add_add_layernorm_input_relations,
                                                add_add_layernorm_output_relations, old_nodes, true);

    FUSION_PASS_CHECK(grad_ret != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE, "failed to fuse new_add_layer_norm_node ."),
                      return FAILED);
  }

  OP_LOGI(FUSED_OP_TYPE.c_str(), "Find x3 successful.");

  OP_LOGI(FUSED_OP_TYPE.c_str(), "AddLayerNormFusionPass graph fusion success!");
  return SUCCESS;
}

Status AddLayerNormFusionPass::Fusion(ge::ComputeGraph& graph, Mapping& mapping, vector<ge::NodePtr>& fusionNodes) {
  auto ret = FusionInner(graph, mapping, fusionNodes);
  if (ret != NOT_CHANGED) {
    return ret;
  }
  if (!is_lnv4) {
    return ret;
  }
  // has checked in fusionInner
  ge::NodePtr lnv4_node = GetNodeFromMapping(PATTERN_LAYERNORM, mapping);
  FusionTurbo new_turbo_instance(graph);
  ret = RemoveFillForLNV4BetaGamma(new_turbo_instance, lnv4_node);
  return ret != SUCCESS ? ret : NOT_CHANGED;
}


inline bool AddLayerNormFusionPass::CheckNodeType(const ge::NodePtr& node, const char* type) {
  auto node_type = node->GetType();
  FUSION_PASS_CHECK(node_type != type,
                    OP_LOGD(FUSED_OP_TYPE.c_str(), "Input node [%s] type not Cast node.",
                            node->GetName().c_str()),
                    return false);
  return true;
}

bool AddLayerNormFusionPass::CheckBetaGammaInputCast(const ge::NodePtr& gamma_input_node, const ge::NodePtr& beta_input_node) {
  bool isBetaCast = CheckNodeType(beta_input_node, CAST);
  bool isGammaCast = CheckNodeType(gamma_input_node, CAST);
  if (isBetaCast && isGammaCast) {
    OP_LOGD(ADDLAYERNORM.c_str(), "Beta and gamma both have same cast before.");
    auto beta_cast_input_type = beta_input_node->GetOpDesc()->GetInputDesc(0).GetDataType();
    auto gamma_cast_input_type = is_lnv4 ? gamma_input_node->GetOpDesc()->GetInputDesc(0).GetDataType() :
                                 beta_input_node->GetOpDesc()->GetInputDesc(0).GetDataType();
    if (beta_cast_input_type == DT_FLOAT && gamma_cast_input_type == DT_FLOAT) {
      OP_LOGD(ADDLAYERNORM.c_str(), "Beta and gamma both cast from fp32.");
      return true;
    }
  }
  OP_LOGD(ADDLAYERNORM.c_str(), "Beta and gamma not both have same cast(fp32->fp16/bf16) before.");
  return false;
}

bool AddLayerNormFusionPass::CheckBiasAddInput(const ge::NodePtr& bias_node) {
  // Bias node should be ADD or RESHAPE
  auto bias_node_type = bias_node->GetType();
  FUSION_PASS_CHECK((bias_node_type != ADD && bias_node_type != RESHAPE),
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Input node [%s] type neither Add nor Reshape, not BiasADD",
                            bias_node->GetName().c_str()),
                    return false);
  // check output num
  auto bias_node_outs = FusionTurbo::GetPeerInNodes(bias_node, 0);
  FUSION_PASS_CHECK(bias_node_outs.size() != 1,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "Input node [%s] have more than 1 out nodes, not BiasADD.",
                            bias_node->GetName().c_str()),
                    return false);
  return true;
}

bool AddLayerNormFusionPass::IsDynamicShape(const ge::NodePtr& node, int index, size_t& size) {
  ge::OpDescPtr node_desc = node->GetOpDesc();
  FUSION_PASS_CHECK(node_desc == nullptr,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "node[%s]'s OpDesc is null, return NOT_CHANGE.", node->GetName().c_str()),
                    return false);
  OP_LOGW(FUSED_OP_TYPE.c_str(), "check node[%s] input[%d] shape.", node->GetName().c_str(), index);

  GeShape shape = node->GetOpDesc()->GetInputDescPtr(index)->GetShape();
  size_t dim_num = shape.GetDimNum();
  FUSION_PASS_CHECK(dim_num <= 0,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "input have %zu dim, return NOT_CHANGE.", dim_num),
                    return false);

  bool dynamic_flag = false;
  size = 1;
  for (size_t i = 0; i < dim_num; i++) {
    size_t dim_value = shape.GetDim(i);
    OP_LOGW(FUSED_OP_TYPE.c_str(), "input[%d] shape size is %zu.", index, dim_value);
    size *= dim_value;
    if (dim_value <= 0) {
      dynamic_flag = true;
    }
  }
  OP_LOGW(FUSED_OP_TYPE.c_str(), "check node[%s] input[%d] shape Finish.", node->GetName().c_str(), index);
  return dynamic_flag;
}

bool AddLayerNormFusionPass::GetFinalDimFromNode(const ge::NodePtr& node, int index,
                                                 size_t& final_dim, size_t& dim_num) {
  ge::OpDescPtr node_desc = node->GetOpDesc();
  FUSION_PASS_CHECK(node_desc == nullptr,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "node[%s]'s OpDesc is null, return NOT_CHANGE.", node->GetName().c_str()),
                    return false);
  OP_LOGW(FUSED_OP_TYPE.c_str(), "check node[%s] input[%d] final dim.", node->GetName().c_str(), index);

  GeShape shape = node->GetOpDesc()->GetInputDescPtr(index)->GetShape();
  dim_num = shape.GetDimNum();
  FUSION_PASS_CHECK(dim_num <= 0,
                    OP_LOGW(FUSED_OP_TYPE.c_str(), "input have %zu dim, return NOT_CHANGE.", dim_num),
                    return false);

  final_dim = shape.GetDim(dim_num - 1);
  OP_LOGW(FUSED_OP_TYPE.c_str(), "node[%s] input[%d] final dim is %zu.", node->GetName().c_str(), index, final_dim);
  return true;
}

REG_PASS("AddLayerNormFusionPass", BUILT_IN_GRAPH_PASS, AddLayerNormFusionPass, SINGLE_SCENE_OPEN);
}  // namespace fe

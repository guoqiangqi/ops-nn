/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv2d_quant_process_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "graph/graph.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "version/ge-compiler_version.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace Conv2dQuantProcessFusion;
namespace {

using BiasOptQuantRollbackStub::QuantProcessMode;

bool IsNodeOfType(const ge::GNodePtr& node, const ge::AscendString& type)
{
    if (node == nullptr) {
        return false;
    }
    ge::AscendString nodeType;
    FUSION_PASS_CHECK_NOLOG(node->GetType(nodeType) != ge::GRAPH_SUCCESS, return false);
    return nodeType == type;
}

bool IsPadNode(const ge::GNodePtr& node) { return IsNodeOfType(node, PAD) || IsNodeOfType(node, PADV3); }

// 老 UtilPlatform::isTiny：Intrinsic_set_l1 支持 f16 不支持 f32（Tiny 产品 L1 无 fp32 能力），
// 数据源与 cube_common.cc ReadPlatFormConfig 同为 PlatformInfoManager 的 intrinsic dtype map。
bool IsTinyProduct()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optiInfo) != 0) {
        return false;
    }
    const auto& intrinsicMap = platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_set_l1"];
    bool supportFp16 = std::find(intrinsicMap.begin(), intrinsicMap.end(), "f16") != intrinsicMap.end();
    bool supportFp32 = std::find(intrinsicMap.begin(), intrinsicMap.end(), "f32") != intrinsicMap.end();
    return supportFp16 && !supportFp32;
}

bool FloatEqual(ge::float32_t lhs, ge::float32_t rhs) { return std::fabs(lhs - rhs) < 1.1920929e-07F; }

// 老 ISAArchVersion 判定的 NpuArch 近似映射（联调确认项）：
// V100/V220 不做 AIPP 调整 -> DAV_2002(310P)；V200/V220 才 NEED_ADJUST -> DAV_1001(910)/DAV_2201(910B)；
// 其余（含 950=DAV_3510）-> NO_NEED_ADJUST。
bool ResolveAippArch(NpuArch& npuArch)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optiInfo) != 0) {
        return false;
    }
    static const std::map<std::string, NpuArch> socToArch = {
        {"Ascend310P", NpuArch::DAV_2002},   {"Ascend910", NpuArch::DAV_1001}, {"Ascend910B", NpuArch::DAV_2201},
        {"Ascend910_93", NpuArch::DAV_2201}, {"Ascend950", NpuArch::DAV_3510}, {"Ascend950PR", NpuArch::DAV_3510},
        {"Ascend950DT", NpuArch::DAV_3510}};
    auto iter = socToArch.find(platformInfo.str_info.short_soc_version);
    if (iter == socToArch.end()) {
        return false;
    }
    npuArch = iter->second;
    return true;
}

// 老 GetAxisIndexByFormat：仅 NCHW/NHWC/HWCN 的 C 轴（conv fmap 实际使用面）
bool GetCAxisIndex(const ge::Format& format, int32_t& cIndex)
{
    static const std::map<ge::Format, int32_t> axisOfFormat = {
        {ge::FORMAT_NCHW, 1}, {ge::FORMAT_NHWC, 3}, {ge::FORMAT_HWCN, 2}};
    auto iter = axisOfFormat.find(format);
    if (iter == axisOfFormat.end()) {
        return false;
    }
    cIndex = iter->second;
    return true;
}
} // namespace

void Conv2DQuantProcessFusionPass::InitMember()
{
    dequantNode = nullptr;
    padNode = nullptr;
    quantNode = nullptr;
    aippNode = nullptr;
    coValue = 1;
    aippFirstConvType = AIPPFirstConvType::NONE_TYPE;
    meanAipp = 0.0F;
    scaleRate = 0.0F;
    aippChnInfo = AippChnInfo();
    quantProcessMode = QuantProcessMode::QUANT_UNDEFINED;
}

// 输入 0（可隔 Pad）回溯到 AscendQuant；输出侧找 AscendDequant
bool Conv2DQuantProcessFusionPass::CheckMatchStructure(const ge::GNode& matchNode)
{
    for (size_t i = 0; i < matchNode.GetInputsSize(); ++i) {
        auto p = matchNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
        ge::AscendString t;
        ge::AscendString nm;
        if (p.first != nullptr) {
            (void)p.first->GetType(t);
            (void)p.first->GetName(nm);
        }
        fprintf(stderr, " [%zu]=%s(%s)", i, p.first == nullptr ? "NULL" : t.GetString(),
                p.first == nullptr ? "-" : nm.GetString());
    }
    fprintf(stderr, "\n");
    padNode = nullptr;
    auto convInputPair = matchNode.GetInDataNodesAndPortIndexs(INPUT_INDEX_0);
    if (IsPadNode(convInputPair.first)) {
        padNode = convInputPair.first;
        auto padInputPair = padNode->GetInDataNodesAndPortIndexs(INPUT_INDEX_0);
        convInputPair = padInputPair;
    }
    FUSION_PASS_CHECK(!IsNodeOfType(convInputPair.first, ASCEND_QUANT),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D input producer is not AscendQuant, no fusion."),
                      return false);
    quantNode = convInputPair.first;

    auto consumers = matchNode.GetOutDataNodesAndPortIndexs(0);
    for (auto& [consumer, inPort] : consumers) {
        (void)inPort;
        if (IsNodeOfType(consumer, ASCEND_DEQUANT)) {
            dequantNode = consumer;
            break;
        }
    }
    FUSION_PASS_CHECK(dequantNode == nullptr,
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D output consumer is not AscendDequant, no fusion."),
                      return false);
    return true;
}

// 老 GetCoValue：按 filter format 的 N 轴取 Co
bool Conv2DQuantProcessFusionPass::GetCoValue(const ge::GNode& cubeNode, int64_t& co) const
{
    ge::TensorDesc filterDesc;
    FUSION_PASS_CHECK(cubeNode.GetInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get conv filter desc failed."), return false);
    int32_t nIndex = -1;
    static const std::map<ge::Format, int32_t> axisOfFormat = {
        {ge::FORMAT_NCHW, 0}, {ge::FORMAT_NHWC, 3}, {ge::FORMAT_HWCN, 3}};
    auto iter = axisOfFormat.find(filterDesc.GetFormat());
    if (iter != axisOfFormat.end()) {
        nIndex = iter->second;
    }
    if (nIndex >= 0 && static_cast<size_t>(nIndex) < filterDesc.GetShape().GetDimNum()) {
        co = filterDesc.GetShape().GetDim(static_cast<size_t>(nIndex));
        return true;
    }
    co = 1;
    return true;
}

ge::GNodePtr Conv2DQuantProcessFusionPass::GetNodeAfterQuant(const ge::GNode& cubeNode) const
{
    auto convInputPair = cubeNode.GetInDataNodesAndPortIndexs(INPUT_INDEX_0);
    if (IsPadNode(convInputPair.first)) {
        return convInputPair.first;
    }
    return nullptr;
}

// 老 SetPadNodeDataType：rollback 时 Pad 双向 desc 改 fp16
ge::Status Conv2DQuantProcessFusionPass::SetPadNodeDataType(ge::GNode& padNodeRef)
{
    ge::TensorDesc inDesc;
    ge::TensorDesc outDesc;
    FUSION_PASS_CHECK(padNodeRef.GetInputDesc(0, inDesc) != ge::GRAPH_SUCCESS ||
                          padNodeRef.GetOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get pad desc failed."), return ge::FAILED);
    inDesc.SetDataType(ge::DT_FLOAT16);
    outDesc.SetDataType(ge::DT_FLOAT16);
    FUSION_PASS_CHECK(padNodeRef.UpdateInputDesc(0, inDesc) != ge::GRAPH_SUCCESS ||
                          padNodeRef.UpdateOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update pad desc to float16 failed."), return ge::FAILED);
    return ge::SUCCESS;
}

// 老 SetDataTypeOfNodes（conv2d 版）：cube 全 desc + Pad 修正改 fp16
ge::Status Conv2DQuantProcessFusionPass::SetDataTypeOfNodes(ge::Graph& graph, ge::GNode& cubeNodeRef)
{
    (void)graph;
    for (size_t i = 0; i < cubeNodeRef.GetInputsSize(); ++i) {
        ge::TensorDesc inDesc;
        if (cubeNodeRef.GetInputDesc(static_cast<uint32_t>(i), inDesc) != ge::GRAPH_SUCCESS) {
            continue;
        }
        inDesc.SetDataType(ge::DT_FLOAT16);
        FUSION_PASS_CHECK(cubeNodeRef.UpdateInputDesc(static_cast<int32_t>(i), inDesc) != ge::GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update conv input [%zu] desc failed.", i),
                          return ge::FAILED);
        if (i == 0) {
            continue;
        }
        auto inPair = cubeNodeRef.GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
        if (inPair.first == nullptr) {
            continue;
        }
        ge::TensorDesc peerOutDesc;
        if (inPair.first == nullptr ||
            inPair.first->GetOutputDesc(static_cast<uint32_t>(inPair.second), peerOutDesc) != ge::GRAPH_SUCCESS) {
            continue;
        }
        peerOutDesc.SetDataType(ge::DT_FLOAT16);
        (void)inPair.first->UpdateOutputDesc(inPair.second, peerOutDesc);
    }
    ge::TensorDesc outDesc;
    FUSION_PASS_CHECK(cubeNodeRef.GetOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get conv output desc failed."), return ge::FAILED);
    outDesc.SetDataType(ge::DT_FLOAT16);
    FUSION_PASS_CHECK(cubeNodeRef.UpdateOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update conv output desc failed."), return ge::FAILED);
    if (padNode != nullptr && SetPadNodeDataType(*padNode) != ge::SUCCESS) {
        OP_LOGE(convDescInfo.nodeNameStr, "Update pad node dtype failed.");
        return ge::FAILED;
    }
    return ge::SUCCESS;
}

// 老 GetQuantProcessMode（conv2d 版）：
// 能力不支持→ROLLBACK；C 维 unknown→跳过；C>16 或不支持 fp16→BIAS_OPTIMIZE；否则 ROLLBACK。
// AIPP first conv / tiny 分支无新框架等价设施，默认关闭（design.md §5.4 差异记录）。
bool Conv2DQuantProcessFusionPass::DecideQuantProcessMode(const ge::GNode& convNode)
{
    if (!BiasOptQuantRollbackStub::IsCubeNodeSupported(convNode)) {
        quantProcessMode = QuantProcessMode::QUANT_ROLLBACK;
        return true;
    }
    ge::TensorDesc quantInDesc;
    FUSION_PASS_CHECK(quantNode->GetInputDesc(0, quantInDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get quant input desc failed."), return false);
    int32_t cIndex = -1;
    FUSION_PASS_CHECK(!GetCAxisIndex(quantInDesc.GetFormat(), cIndex),
                      OP_LOGE(convDescInfo.nodeNameStr, "Can not get C index of quant input format."), return false);
    if (ConvFusionUtilsPass::IsUnknownShape(quantInDesc)) {
        OP_LOGD(convDescInfo.nodeNameStr, "Quant input is unknown shape, skip fusion.");
        return false;
    }
    auto cDim = quantInDesc.GetShape().GetDim(static_cast<size_t>(cIndex));
    bool cubeSupportFp16 = BiasOptQuantRollbackStub::IsCubeSupportDtype(convNode, ge::DT_FLOAT16);
    if (cDim > FP16_C0 || !cubeSupportFp16 || IsTinyProduct()) {
        quantProcessMode = QuantProcessMode::BIAS_OPTIMIZE;
    } else {
        quantProcessMode = QuantProcessMode::QUANT_ROLLBACK;
    }
    FUSION_PASS_CHECK(!GetCoValue(convNode, coValue), OP_LOGE(convDescInfo.nodeNameStr, "Get Co value failed."),
                      return false);
    return true;
}

bool Conv2DQuantProcessFusionPass::MeetRequirements(const ge::GNode& convNode)
{
    OP_LOGD(convDescInfo.nodeNameStr, "Begin to do Conv2DQuantProcessFusionPass.");
    return DecideQuantProcessMode(convNode);
}

std::set<ge::AscendString> Conv2DQuantProcessFusionPass::GetNodeTypes() const { return {CONV2D}; }

void Conv2DQuantProcessFusionPass::PrintGraphStructure() const
{
    OP_LOGI(convDescInfo.nodeNameStr, "Conv2DQuantProcess fusion done: mode [%d], with pad [%d].",
            static_cast<int32_t>(quantProcessMode), padNode != nullptr);
}

bool Conv2DQuantProcessFusionPass::IsFirstLayerQuantEnabled(const ge::CustomPassContext& passContext) const
{
    ge::AscendString optionValue;
    if (passContext.GetOptionValue(ge::AscendString(OPTION_FIRST_LAYER_QUANT.c_str()), optionValue) !=
        ge::GRAPH_SUCCESS) {
        OP_LOGD(convDescInfo.nodeNameStr, "Option [%s] not set, first layer quantization disabled.",
                OPTION_FIRST_LAYER_QUANT.c_str());
        return false;
    }
    return optionValue == ge::AscendString("true");
}

// CANN 9.2.0 受限点：GNode 未导出 NamedAttrs attr 读取（Operator::GetAttr 有 NamedAttrs 重载但
// GNode 无桥接，NamedAttrs 定义头未导出）。AIPP 通道值暂不可读，返回失败使判定走 NONE 分支。
// CANN 导出后按老实现补：GetAttr(ATTR_NAME_AIPP, namedAttrs) + namedAttrs.GetItem(key).GetValue<T>。
ge::Status Conv2DQuantProcessFusionPass::GetAippCfgInfo(const ge::GNode& aippNodeRef)
{
    (void)aippNodeRef;
    OP_LOGD(convDescInfo.nodeNameStr, "Aipp NamedAttrs read is not supported by current CANN GNode API.");
    return ge::FAILED;
}

bool Conv2DQuantProcessFusionPass::CheckAippVarChn() const
{
    if (aippChnInfo.varReciChnVec.empty()) {
        return false;
    }
    for (size_t i = 1; i < aippChnInfo.varReciChnVec.size(); ++i) {
        if (!FloatEqual(aippChnInfo.varReciChnVec[i], aippChnInfo.varReciChnVec[0])) {
            OP_LOGD(convDescInfo.nodeNameStr, "Aipp not all var channel's value is equal.");
            return false;
        }
    }
    return true;
}

// 老 QuantParamRevise：按 AIPP var_reci 均值改写 quant 的 scale/offset，记录 scale_rate 供 dequant/host op
ge::Status Conv2DQuantProcessFusionPass::QuantParamRevise()
{
    FUSION_PASS_CHECK(dequantNode == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Dequant node is null."),
                      return ge::FAILED);
    FUSION_PASS_CHECK(aippChnInfo.varReciChnVec.empty() || aippChnInfo.meanChnVec.empty(),
                      OP_LOGE(convDescInfo.nodeNameStr, "Aipp channel info is empty."), return ge::FAILED);
    ge::float32_t qScale = 0.0F;
    FUSION_PASS_CHECK(quantNode->GetAttr(ATTR_SCALE.c_str(), qScale) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get quant scale attr failed."), return ge::FAILED);
    FUSION_PASS_CHECK(FloatEqual(qScale, 0.0F), OP_LOGE(convDescInfo.nodeNameStr, "Quant scale is 0."),
                      return ge::FAILED);
    ge::float32_t newScale = FloatEqual(aippChnInfo.varReciChnVec[0], 0.0F) ? 0.0F :
                                                                              1.0F / aippChnInfo.varReciChnVec[0];
    FUSION_PASS_CHECK(quantNode->SetAttr(ATTR_SCALE.c_str(), newScale) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set quant scale attr failed."), return ge::FAILED);
    ge::float32_t newOffset = 0.0F;
    for (size_t i = 0; i < aippChnInfo.meanChnVec.size(); ++i) {
        newOffset += aippChnInfo.meanChnVec[i] + aippChnInfo.minChnVec[i];
    }
    if (!aippChnInfo.meanChnVec.empty()) {
        newOffset /= static_cast<ge::float32_t>(aippChnInfo.meanChnVec.size());
    }
    meanAipp = newOffset;
    newOffset = newOffset - static_cast<ge::float32_t>(K_BASE_OFFSET);
    FUSION_PASS_CHECK(quantNode->SetAttr(ATTR_OFFSET.c_str(), newOffset) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set quant offset attr failed."), return ge::FAILED);
    scaleRate = newScale / qScale;
    FUSION_PASS_CHECK(dequantNode->SetAttr(K_QUANT_SCALE_RATE.c_str(), scaleRate) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set dequant scale rate attr failed."), return ge::FAILED);
    return ge::SUCCESS;
}

// 老 IsAippWithFirstConv + PostProcAfterOptimize 合并到 PreImpl/ReplaceImpl 的调用时序见各函数
ge::Status Conv2DQuantProcessFusionPass::ConvFusionPreImpl(ge::GraphPtr& graph, ge::GNode& convNode,
                                                           ge::CustomPassContext& passContext)
{
    (void)graph;
    (void)convNode;
    if (!IsFirstLayerQuantEnabled(passContext)) {
        return ge::SUCCESS;
    }
    if (quantNode == nullptr || quantNode->GetInputsSize() != 1) {
        OP_LOGD(convDescInfo.nodeNameStr, "Quant node in data size is not one, no aipp adjust.");
        return ge::SUCCESS;
    }
    auto preNode = quantNode->GetInDataNodesAndPortIndexs(INPUT_INDEX_0).first;
    if (!IsNodeOfType(preNode, AIPP)) {
        OP_LOGD(convDescInfo.nodeNameStr, "Quant input producer is not Aipp, no aipp adjust.");
        return ge::SUCCESS;
    }
    NpuArch npuArch = NpuArch::DAV_RESV;
    if (!ResolveAippArch(npuArch)) {
        return ge::SUCCESS;
    }
    if (npuArch == NpuArch::DAV_2002) {
        OP_LOGD(convDescInfo.nodeNameStr, "Current arch not support aipp adjust yet.");
        return ge::SUCCESS;
    }
    if (npuArch != NpuArch::DAV_1001 && npuArch != NpuArch::DAV_2201) {
        OP_LOGD(convDescInfo.nodeNameStr, "Current arch no need adjust aipp param.");
        aippFirstConvType = AIPPFirstConvType::NO_NEED_ADJUST_TYPE;
        if (quantProcessMode == QuantProcessMode::QUANT_ROLLBACK) {
            quantProcessMode = QuantProcessMode::BIAS_OPTIMIZE;
        }
        return ge::SUCCESS;
    }
    FUSION_PASS_CHECK(GetAippCfgInfo(*preNode) != ge::GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "Get aipp cfg info failed, no aipp adjust."),
                      return ge::SUCCESS);
    if (!CheckAippVarChn()) {
        return ge::SUCCESS;
    }
    aippNode = preNode;
    bool needAdjust = true;
    FUSION_PASS_CHECK(quantNode->SetAttr(K_AIPP_QUANT_NEED_ADJUST.c_str(), needAdjust) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set quant aipp adjust flag failed."), return ge::FAILED);
    aippFirstConvType = AIPPFirstConvType::NEED_ADJUST_TYPE;
    FUSION_PASS_CHECK(QuantParamRevise() != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Quant param revise failed."), return ge::FAILED);
    if (quantProcessMode == QuantProcessMode::QUANT_ROLLBACK) {
        quantProcessMode = QuantProcessMode::BIAS_OPTIMIZE;
    }
    return ge::SUCCESS;
}

// 老 PostProcAfterOptimize：NEED_ADJUST 时回写 AIPP mean 向量 + host op 的 scale_rate
void Conv2DQuantProcessFusionPass::PostProcAfterOptimize(const std::vector<ge::GNode>& nodesAfterFuse)
{
    if (aippFirstConvType != AIPPFirstConvType::NEED_ADJUST_TYPE || aippNode == nullptr) {
        return;
    }
    std::vector<int64_t> aippMeanVec;
    for (size_t i = 0; i < aippChnInfo.meanChnVec.size(); ++i) {
        int64_t meanTmp = static_cast<int64_t>(std::round(
                              static_cast<double>(aippChnInfo.meanChnVec[i] + aippChnInfo.minChnVec[i]) - meanAipp)) +
                          K_BASE_OFFSET;
        aippMeanVec.emplace_back(meanTmp);
    }
    if (aippNode->SetAttr(K_AIPP_QUANT_MEAN_VEC.c_str(), aippMeanVec) != ge::GRAPH_SUCCESS) {
        OP_LOGE(convDescInfo.nodeNameStr, "Aipp set mean attr failed.");
        return;
    }
    for (const auto& node : nodesAfterFuse) {
        ge::AscendString nodeType;
        FUSION_PASS_CHECK_NOLOG(node.GetType(nodeType) != ge::GRAPH_SUCCESS, continue);
        if (nodeType != ge::AscendString("QuantBiasOptimization")) {
            continue;
        }
        if (node.SetAttr(K_QUANT_SCALE_RATE.c_str(), scaleRate) != ge::GRAPH_SUCCESS) {
            OP_LOGE(convDescInfo.nodeNameStr, "Set bias host cpu op scale rate failed.");
        }
        break;
    }
}

bool Conv2DQuantProcessFusionPass::ConvFusionReplaceImpl(ge::GraphPtr& graph, ge::GNode& convNode,
                                                         ge::CustomPassContext& passContext)
{
    std::vector<ge::GNode> nodesBeforeFuse = {convNode};
    if (quantNode != nullptr) {
        nodesBeforeFuse.emplace_back(*quantNode);
    }
    if (padNode != nullptr) {
        nodesBeforeFuse.emplace_back(*padNode);
    }
    if (dequantNode != nullptr) {
        nodesBeforeFuse.emplace_back(*dequantNode);
    }
    FUSION_PASS_CHECK_NOLOG(!CanFuseNodes(nodesBeforeFuse), return false);

    FUSION_PASS_CHECK(BiasOptQuantRollbackStub::SetGroupInfoForAscendWeightQuantNodes(convNode) != ge::SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set group info failed."), return false);

    auto dequantInPair = dequantNode->GetInDataNodesAndPortIndexs(0);
    BiasOptQuantRollbackStub::QuantRollbackPattern pattern;
    pattern.cubeNode = dequantInPair.first;
    FUSION_PASS_CHECK(pattern.cubeNode == nullptr,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get conv GNodePtr from dequant input failed."), return false);
    pattern.dequantNode = dequantNode;
    pattern.quantNode = quantNode;
    pattern.co = coValue;
    pattern.nodeAfterQuant = GetNodeAfterQuant(convNode);
    if (pattern.nodeAfterQuant == nullptr) {
        pattern.nodeAfterQuant = pattern.cubeNode;
    }
    BiasOptQuantRollbackStub::FusionResult result;
    if (quantProcessMode == QuantProcessMode::BIAS_OPTIMIZE) {
        FUSION_PASS_CHECK(BiasOptQuantRollbackStub::BiasOptimize(*graph, pattern, result) != ge::SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Bias optimize failed."), return false);
    } else {
        auto setDtype = [this](ge::Graph& graphRef, ge::GNode& cubeNodeRef) {
            return this->SetDataTypeOfNodes(graphRef, cubeNodeRef);
        };
        FUSION_PASS_CHECK(BiasOptQuantRollbackStub::QuantRollback(*graph, pattern, setDtype, result) != ge::SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Quant rollback failed."), return false);
    }

    std::vector<ge::GNode> nodesAfterFuse = {convNode};
    nodesAfterFuse.insert(nodesAfterFuse.end(), result.nodesAfterFuse.begin(), result.nodesAfterFuse.end());
    PostProcAfterOptimize(nodesAfterFuse);
    FUSION_PASS_CHECK_NOLOG(!ReportFuseNodes(nodesBeforeFuse, nodesAfterFuse, passContext), return false);

    for (auto& nodeToRemove : result.nodesToRemove) {
        if (nodeToRemove != nullptr && graph->RemoveNode(*nodeToRemove) != ge::GRAPH_SUCCESS) {
            OP_LOGE(convDescInfo.nodeNameStr, "Remove node failed after report fuse.");
            return false;
        }
    }
    return true;
}

#if GE_COMPILER_VERSION_NUM >= 90100000U
REG_FUSION_PASS(Conv2DQuantProcessFusionPass).Stage(ge::CustomPassStage::kCompatibleInherited);
#endif
} // namespace Ops

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv2d_quant_process_base_stub.h"

#include <atomic>
#include <map>

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace {
using namespace ConvFusionUtils;

using BiasOptQuantRollbackStub::FusionResult;
using BiasOptQuantRollbackStub::HostOpMode;
using BiasOptQuantRollbackStub::QuantRollbackPattern;

const std::string STUB_NAME = "Conv2dQuantProcessBaseStub";
const std::string ATTR_SCALE = "scale";
const std::string ATTR_OFFSET = "offset";
const std::string ATTR_OFFSET_X = "offset_x";
const std::string ATTR_DST_TYPE = "dst_type";
const std::string ATTR_CUBE_OP_TYPE = "cube_op_type";
const std::string ATTR_GROUPS = "groups";
const std::string ATTR_SOC_VERSION = "soc_version";
const std::string ATTR_FROM_CONST = "_is_come_from_const_op";
const std::string ATTR_WEIGHT_TRANSPOSE = "weight_transpose";
const ge::AscendString QUANT_WEIGHT_ROLL_BACK = "QuantWeightRollBack";
const ge::AscendString QUANT_BIAS_ROLL_BACK = "QuantBiasRollBack";
const ge::AscendString QUANT_BIAS_OPTIMIZATION = "QuantBiasOptimization";
const ge::AscendString ASCEND_WEIGHT_QUANT = "AscendWeightQuant";
const ge::AscendString DATA = "Data";
constexpr int32_t DEQUANT_SCALE_INDEX = 1;
constexpr int64_t GROUPS_DEFAULT = 1;
constexpr size_t SINGLE_CONSUMER = 1;

// host op 输入挂接在 conv 原输入边上的锚点（老 TENSOR_NAME_OF_HOST_CPU_OP/ORIGINAL_CONV_ANCHOR_INDEX 的 conv2d 三模式）
struct HostOpIr {
    ge::AscendString opType;
    uint32_t mode;
    std::vector<uint32_t> convAnchorIndexes; // conv 侧输入边锚点，首元素为主边
    std::vector<std::string> tensorNames;    // host op 输入名，与锚点一一对应
};

const HostOpIr HOST_OP_TABLE[] = {
    {QUANT_WEIGHT_ROLL_BACK, static_cast<uint32_t>(HostOpMode::WEIGHT_ROLL_BACK_MODE), {1}, {"cube_filter"}},
    {QUANT_BIAS_ROLL_BACK, static_cast<uint32_t>(HostOpMode::BIAS_ROLL_BACK_MODE), {2}, {"cube_bias"}},
    {QUANT_BIAS_OPTIMIZATION,
     static_cast<uint32_t>(HostOpMode::BIAS_OPTIMIZATION_MODE),
     {2, 1},
     {"cube_optimization_bias", "cube_optimization_filter"}},
};

bool ResolveNpuArch(NpuArch& npuArch)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != 0) {
        OP_LOGD(STUB_NAME, "Get platform info failed.");
        return false;
    }
    static const std::map<std::string, NpuArch> socToArch = {{"Ascend950", NpuArch::DAV_3510},
                                                             {"Ascend950PR", NpuArch::DAV_3510},
                                                             {"Ascend950DT", NpuArch::DAV_3510},
                                                             {"Ascend950PR_9599", NpuArch::DAV_3510}};
    auto iter = socToArch.find(platformInfo.str_info.short_soc_version);
    if (iter == socToArch.end()) {
        OP_LOGD(STUB_NAME, "Soc [%s] not in support list.", platformInfo.str_info.short_soc_version.c_str());
        return false;
    }
    npuArch = iter->second;
    return true;
}

ge::GNodePtr GetInputNode(const ge::GNode& node, int32_t index)
{
    auto pair = node.GetInDataNodesAndPortIndexs(static_cast<size_t>(index));
    return pair.first;
}

bool IsNodeOfType(const ge::GNodePtr& node, const ge::AscendString& type)
{
    if (node == nullptr) {
        return false;
    }
    ge::AscendString nodeType;
    FUSION_PASS_CHECK_NOLOG(node->GetType(nodeType) != ge::GRAPH_SUCCESS, return false);
    return nodeType == type;
}

// 老 GetWeightNodesOfCubeNode：标准链 weight_const→AscendWeightQuant→conv；caffe 链 weight_const→conv
bool GetWeightNodes(const ge::GNode& cubeNode, ge::GNodePtr& weightConstNode, ge::GNodePtr& ascendWeightQuantNode)
{
    auto weightInput = GetInputNode(cubeNode, INPUT_FILTER_INDEX);
    FUSION_PASS_CHECK(weightInput == nullptr, OP_LOGE(STUB_NAME, "Get conv weight input node failed."), return false);

    auto weightInputFirstInput = GetInputNode(*weightInput, 0);
    if (weightInputFirstInput == nullptr || IsNodeOfType(weightInput, DATA)) {
        ascendWeightQuantNode = nullptr;
        weightConstNode = weightInput;
        return true;
    }
    ascendWeightQuantNode = weightInput;
    weightConstNode = weightInputFirstInput;
    return weightConstNode != nullptr;
}

ge::Status SetQuantParameters(ge::GNode& cubeNode, const ge::GNode& quantNode)
{
    ge::float32_t offsetA = 0.0F;
    if (quantNode.GetAttr(ATTR_OFFSET.c_str(), offsetA) != ge::GRAPH_SUCCESS) {
        OP_LOGD(STUB_NAME, "Get quant offset attr failed, use 0.");
    }
    int64_t offsetX = static_cast<int64_t>(static_cast<int32_t>(offsetA));
    FUSION_PASS_CHECK(cubeNode.SetAttr(ATTR_OFFSET_X.c_str(), offsetX) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Set conv offset_x attr failed."), return ge::FAILED);
    return ge::SUCCESS;
}

bool IsCubeHasBiasInput(const ge::GNode& cubeNode) { return GetInputNode(cubeNode, INPUT_BIAS_INDEX) != nullptr; }

ge::Status UpdateBiasDescs(ge::Graph& graph, ge::GNode& cubeNode, const std::vector<int64_t>& biasShape,
                           const ge::Format& biasFormat)
{
    ge::TensorDesc desc(ge::Shape(biasShape), biasFormat, ge::DT_INT32);
    desc.SetOriginShape(ge::Shape(biasShape));
    desc.SetOriginFormat(biasFormat);
    FUSION_PASS_CHECK(cubeNode.UpdateInputDesc(static_cast<int32_t>(INPUT_BIAS_INDEX), desc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Update conv bias input desc failed."), return ge::FAILED);
    return ge::SUCCESS;
}

ge::Status CreateZeroBiasInput(ge::Graph& graph, ge::GNode& cubeNode, int64_t co, FusionResult& result)
{
    ge::TensorDesc fmapDesc;
    FUSION_PASS_CHECK(cubeNode.GetInputDesc(0, fmapDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Get conv input 0 desc failed."), return ge::FAILED);
    std::vector<int64_t> biasShape = {co};
    ge::AscendString cubeName;
    (void)cubeNode.GetName(cubeName);
    ge::es::CompliantNodeBuilder builder(&graph);
    ge::GNode biasNode = builder.OpType("Const")
                             .Name((cubeName.GetString() + std::string("_quant_bias")).c_str())
                             .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();
    std::vector<uint8_t> zeroData(static_cast<size_t>(co) * sizeof(int32_t), 0);
    ge::Tensor biasTensor(ge::TensorDesc(ge::Shape(biasShape), ge::FORMAT_ND, ge::DT_INT32));
    biasTensor.SetData(zeroData.data(), zeroData.size());
    FUSION_PASS_CHECK(biasNode.SetAttr(ge::AscendString("value"), biasTensor) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Set zero bias tensor data failed."), return ge::FAILED);
    ge::TensorDesc outDesc(ge::Shape(biasShape), ge::FORMAT_ND, ge::DT_INT32);
    outDesc.SetOriginFormat(ge::FORMAT_ND);
    outDesc.SetOriginShape(ge::Shape(biasShape));
    FUSION_PASS_CHECK(biasNode.UpdateOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Update zero bias output desc failed."), return ge::FAILED);
    result.nodesAfterFuse.emplace_back(biasNode);
    FUSION_PASS_CHECK(
        graph.AddDataEdge(biasNode, 0, cubeNode, static_cast<uint32_t>(INPUT_BIAS_INDEX)) != ge::GRAPH_SUCCESS,
        OP_LOGE(STUB_NAME, "Link zero bias const to conv failed."), return ge::FAILED);
    return UpdateBiasDescs(graph, cubeNode, biasShape, fmapDesc.GetFormat());
}

// 老 CreateNewHostCpuOp：按 HostOpIr 建 host 节点并挂边（主边串接、deq_scale 旁引）
ge::Status CreateHostOp(ge::Graph& graph, QuantRollbackPattern& pattern, const HostOpIr& hostOpIr, FusionResult& result)
{
    FUSION_PASS_CHECK(pattern.weightConstNode == nullptr, OP_LOGE(STUB_NAME, "Weight const node is null."),
                      return ge::FAILED);
    std::vector<ge::es::CompliantNodeBuilder::IrInputDef> inputDefs;
    for (const auto& tensorName : hostOpIr.tensorNames) {
        inputDefs.push_back({tensorName, ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""});
    }
    inputDefs.push_back({"dequant_scale", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""});
    static std::atomic<uint64_t> hostOpId = 0;
    auto hostName = std::string(hostOpIr.opType.GetString()) + "_" + std::to_string(hostOpId.fetch_add(1));
    ge::es::CompliantNodeBuilder builder(&graph);
    ge::GNode hostNode = builder.OpType(hostOpIr.opType.GetString())
                             .Name(hostName.c_str())
                             .IrDefInputs(inputDefs)
                             .IrDefOutputs({{"cube_quant_roll_back_output",
                                             ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();
    result.nodesAfterFuse.emplace_back(hostNode);

    for (size_t i = 0; i < hostOpIr.convAnchorIndexes.size(); ++i) {
        uint32_t convAnchor = hostOpIr.convAnchorIndexes[i];
        auto peerPair = pattern.cubeNode->GetInDataNodesAndPortIndexs(convAnchor);
        if (convAnchor == static_cast<uint32_t>(INPUT_FILTER_INDEX)) {
            FUSION_PASS_CHECK(graph.AddDataEdge(*pattern.weightConstNode, 0, hostNode, i) != ge::GRAPH_SUCCESS,
                              OP_LOGE(STUB_NAME, "Link weight const to host op failed."), return ge::FAILED);
        } else {
            FUSION_PASS_CHECK(peerPair.first == nullptr ||
                                  graph.AddDataEdge(*peerPair.first, peerPair.second, hostNode, i) != ge::GRAPH_SUCCESS,
                              OP_LOGE(STUB_NAME, "Link bias producer to host op failed."), return ge::FAILED);
        }
        if (i == 0) {
            FUSION_PASS_CHECK(
                graph.RemoveEdge(*peerPair.first, peerPair.second, *pattern.cubeNode, convAnchor) != ge::GRAPH_SUCCESS,
                OP_LOGE(STUB_NAME, "Remove original main edge failed."), return ge::FAILED);
            FUSION_PASS_CHECK(graph.AddDataEdge(hostNode, 0, *pattern.cubeNode, convAnchor) != ge::GRAPH_SUCCESS,
                              OP_LOGE(STUB_NAME, "Link host op to conv failed."), return ge::FAILED);
        }
    }
    size_t scaleIndex = hostOpIr.convAnchorIndexes.size();
    auto scalePair = pattern.dequantNode->GetInDataNodesAndPortIndexs(static_cast<size_t>(DEQUANT_SCALE_INDEX));
    FUSION_PASS_CHECK(scalePair.first == nullptr || graph.AddDataEdge(*scalePair.first, scalePair.second, hostNode,
                                                                      scaleIndex) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Link deq_scale to host op failed."), return ge::FAILED);

    int64_t groups = GROUPS_DEFAULT;
    (void)pattern.cubeNode->GetAttr(ATTR_GROUPS.c_str(), groups);
    int32_t dstType = static_cast<int32_t>(ge::DT_INT8);
    if (pattern.ascendWeightQuantNode != nullptr) {
        (void)pattern.ascendWeightQuantNode->GetAttr(ATTR_DST_TYPE.c_str(), dstType);
    }
    ge::AscendString cubeType;
    (void)pattern.cubeNode->GetType(cubeType);
    bool isRollBack = hostOpIr.mode == static_cast<uint32_t>(HostOpMode::WEIGHT_ROLL_BACK_MODE) ||
                      hostOpIr.mode == static_cast<uint32_t>(HostOpMode::BIAS_ROLL_BACK_MODE);
    bool fromConst = true;
    FUSION_PASS_CHECK(hostNode.SetAttr(ATTR_GROUPS.c_str(), groups) != ge::GRAPH_SUCCESS ||
                          hostNode.SetAttr(ATTR_FROM_CONST.c_str(), fromConst) != ge::GRAPH_SUCCESS ||
                          hostNode.SetAttr(ATTR_CUBE_OP_TYPE.c_str(), cubeType) != ge::GRAPH_SUCCESS ||
                          hostNode.SetAttr(ATTR_DST_TYPE.c_str(), dstType) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Set host op base attrs failed."), return ge::FAILED);
    if (isRollBack) {
        ge::float32_t scaleA = 0.0F;
        (void)pattern.quantNode->GetAttr(ATTR_SCALE.c_str(), scaleA);
        FUSION_PASS_CHECK(hostNode.SetAttr(ATTR_SCALE.c_str(), scaleA) != ge::GRAPH_SUCCESS,
                          OP_LOGE(STUB_NAME, "Set host op scale attr failed."), return ge::FAILED);
    } else {
        ge::AscendString socVersion;
        fe::OptionalInfo optiInfo;
        fe::PlatformInfo platformInfo;
        if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optiInfo) == 0) {
            socVersion = platformInfo.str_info.short_soc_version.c_str();
        }
        ge::float32_t offsetA = 0.0F;
        (void)pattern.quantNode->GetAttr(ATTR_OFFSET.c_str(), offsetA);
        FUSION_PASS_CHECK(hostNode.SetAttr(ATTR_SOC_VERSION.c_str(), socVersion) != ge::GRAPH_SUCCESS ||
                              hostNode.SetAttr(ATTR_OFFSET.c_str(), offsetA) != ge::GRAPH_SUCCESS,
                          OP_LOGE(STUB_NAME, "Set host op optimize attrs failed."), return ge::FAILED);
    }
    return ge::SUCCESS;
}

// 老 ChangeQuantNodeEdge：quant 单消费者时整体摘除；多消费者仅断本链不删节点
ge::Status ChangeQuantNodeEdge(ge::Graph& graph, QuantRollbackPattern& pattern, FusionResult& result)
{
    auto& quantNode = pattern.quantNode;
    auto& nodeAfterQuant = pattern.nodeAfterQuant;
    auto consumers = quantNode->GetOutDataNodesAndPortIndexs(0);
    auto inputPair = quantNode->GetInDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(inputPair.first == nullptr || nodeAfterQuant == nullptr,
                      OP_LOGE(STUB_NAME, "Get quant input or node after quant failed."), return ge::FAILED);
    FUSION_PASS_CHECK(graph.RemoveEdge(*quantNode, 0, *nodeAfterQuant, 0) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Remove quant to next edge failed."), return ge::FAILED);
    FUSION_PASS_CHECK(graph.AddDataEdge(*inputPair.first, inputPair.second, *nodeAfterQuant, 0) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Relink quant producer to next node failed."), return ge::FAILED);
    if (consumers.size() != SINGLE_CONSUMER) {
        OP_LOGD(STUB_NAME, "Quant node has multiple consumers, only cut this chain and keep the node.");
        return ge::SUCCESS;
    }
    FUSION_PASS_CHECK(graph.RemoveEdge(*inputPair.first, inputPair.second, *quantNode, 0) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Remove quant input edge failed."), return ge::FAILED);
    result.nodesToRemove.emplace_back(quantNode);
    return ge::SUCCESS;
}

// 老 ChangeDequantNodeEdge：断 dequant 全部输入边、输出重定向至 conv，节点待删
ge::Status ChangeDequantNodeEdge(ge::Graph& graph, QuantRollbackPattern& pattern, FusionResult& result)
{
    auto& dequantNode = pattern.dequantNode;
    auto inputPair = dequantNode->GetInDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(inputPair.first == nullptr, OP_LOGE(STUB_NAME, "Get dequant input failed."), return ge::FAILED);
    auto consumers = dequantNode->GetOutDataNodesAndPortIndexs(0);
    for (auto& [consumer, inPort] : consumers) {
        FUSION_PASS_CHECK(graph.RemoveEdge(*dequantNode, 0, *consumer, inPort) != ge::GRAPH_SUCCESS,
                          OP_LOGE(STUB_NAME, "Remove dequant output edge failed."), return ge::FAILED);
        FUSION_PASS_CHECK(graph.AddDataEdge(*inputPair.first, inputPair.second, *consumer, inPort) != ge::GRAPH_SUCCESS,
                          OP_LOGE(STUB_NAME, "Relink conv output to dequant consumer failed."), return ge::FAILED);
    }
    for (size_t i = 0; i < dequantNode->GetInputsSize(); ++i) {
        auto inPair = dequantNode->GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
        if (inPair.first != nullptr) {
            (void)graph.RemoveEdge(*inPair.first, inPair.second, *dequantNode, static_cast<uint32_t>(i));
        }
    }
    result.nodesToRemove.emplace_back(dequantNode);
    return ge::SUCCESS;
}

// 老 WeightRollbackDeleteIsolateNodes：标准链下删除孤立的 AscendWeightQuant 与 offset_const
ge::Status MarkIsolatedWeightQuantNodes(QuantRollbackPattern& pattern, FusionResult& result)
{
    if (pattern.ascendWeightQuantNode == nullptr) {
        return ge::SUCCESS;
    }
    if (!pattern.ascendWeightQuantNode->GetOutDataNodesAndPortIndexs(0).empty()) {
        return ge::SUCCESS;
    }
    auto offsetPair = pattern.ascendWeightQuantNode->GetInDataNodesAndPortIndexs(1);
    result.nodesToRemove.emplace_back(pattern.ascendWeightQuantNode);
    if (offsetPair.first != nullptr && offsetPair.first->GetOutDataNodesAndPortIndexs(0).size() == SINGLE_CONSUMER) {
        result.nodesToRemove.emplace_back(offsetPair.first);
    }
    return ge::SUCCESS;
}
} // namespace

namespace BiasOptQuantRollbackStub {

bool IsCubeNodeSupported(const ge::GNode& cubeNode)
{
    NpuArch npuArch = NpuArch::DAV_RESV;
    if (!ResolveNpuArch(npuArch)) {
        OP_LOGD(STUB_NAME, "Cube node soc resolve failed, rollback.");
        return false;
    }
    return true;
}

bool IsCubeSupportDtype(const ge::GNode& cubeNode, const ge::DataType& dtype)
{
    NpuArch npuArch = NpuArch::DAV_RESV;
    if (!ResolveNpuArch(npuArch) || npuArch != NpuArch::DAV_3510) {
        OP_LOGD(STUB_NAME, "Cube node arch not support dtype check, treat as unsupported.");
        return false;
    }
    (void)dtype;
    return true;
}

ge::Status SetGroupInfoForAscendWeightQuantNodes(const ge::GNode& cubeNode)
{
    auto weightQuantNode = GetInputNode(cubeNode, INPUT_FILTER_INDEX);
    FUSION_PASS_CHECK(!IsNodeOfType(weightQuantNode, ASCEND_WEIGHT_QUANT),
                      OP_LOGD(STUB_NAME, "Weight input is not AscendWeightQuant, skip group info."),
                      return ge::SUCCESS);
    int64_t groups = GROUPS_DEFAULT;
    (void)cubeNode.GetAttr(ATTR_GROUPS.c_str(), groups);
    FUSION_PASS_CHECK(weightQuantNode->SetAttr(ATTR_GROUPS.c_str(), groups) != ge::GRAPH_SUCCESS,
                      OP_LOGE(STUB_NAME, "Set groups to AscendWeightQuant failed."), return ge::FAILED);
    return ge::SUCCESS;
}

ge::Status BiasOptimize(ge::Graph& graph, QuantRollbackPattern& pattern, FusionResult& result)
{
    FUSION_PASS_CHECK(pattern.cubeNode == nullptr || pattern.dequantNode == nullptr || pattern.quantNode == nullptr,
                      OP_LOGE(STUB_NAME, "Pattern nodes are null."), return ge::FAILED);
    ge::TensorDesc scaleDesc;
    FUSION_PASS_CHECK(
        pattern.dequantNode->GetInputDesc(static_cast<uint32_t>(DEQUANT_SCALE_INDEX), scaleDesc) != ge::GRAPH_SUCCESS ||
            scaleDesc.GetShape().GetDimNum() != 1,
        OP_LOGE(STUB_NAME, "Deq_scale shape is not 1-D, bias optimize failed."), return ge::FAILED);
    FUSION_PASS_CHECK(SetQuantParameters(*pattern.cubeNode, *pattern.quantNode) != ge::SUCCESS,
                      OP_LOGE(STUB_NAME, "Set quant parameters failed."), return ge::FAILED);
    if (!IsCubeHasBiasInput(*pattern.cubeNode)) {
        FUSION_PASS_CHECK(CreateZeroBiasInput(graph, *pattern.cubeNode, pattern.co, result) != ge::SUCCESS,
                          OP_LOGE(STUB_NAME, "Create zero bias input failed."), return ge::FAILED);
    }
    FUSION_PASS_CHECK(!GetWeightNodes(*pattern.cubeNode, pattern.weightConstNode, pattern.ascendWeightQuantNode),
                      OP_LOGE(STUB_NAME, "Get weight nodes failed."), return ge::FAILED);
    FUSION_PASS_CHECK(CreateHostOp(graph, pattern, HOST_OP_TABLE[2], result) != ge::SUCCESS,
                      OP_LOGE(STUB_NAME, "Create QuantBiasOptimization host op failed."), return ge::FAILED);
    return ge::SUCCESS;
}

ge::Status QuantRollback(ge::Graph& graph, QuantRollbackPattern& pattern, const SetDtypeFn& setDtype,
                         FusionResult& result)
{
    FUSION_PASS_CHECK(pattern.cubeNode == nullptr || pattern.dequantNode == nullptr || pattern.quantNode == nullptr,
                      OP_LOGE(STUB_NAME, "Pattern nodes are null."), return ge::FAILED);
    FUSION_PASS_CHECK(!GetWeightNodes(*pattern.cubeNode, pattern.weightConstNode, pattern.ascendWeightQuantNode),
                      OP_LOGE(STUB_NAME, "Get weight nodes failed."), return ge::FAILED);
    FUSION_PASS_CHECK(CreateHostOp(graph, pattern, HOST_OP_TABLE[0], result) != ge::SUCCESS,
                      OP_LOGE(STUB_NAME, "Create QuantWeightRollBack host op failed."), return ge::FAILED);
    if (IsCubeHasBiasInput(*pattern.cubeNode)) {
        FUSION_PASS_CHECK(CreateHostOp(graph, pattern, HOST_OP_TABLE[1], result) != ge::SUCCESS,
                          OP_LOGE(STUB_NAME, "Create QuantBiasRollBack host op failed."), return ge::FAILED);
    }
    FUSION_PASS_CHECK(MarkIsolatedWeightQuantNodes(pattern, result) != ge::SUCCESS,
                      OP_LOGE(STUB_NAME, "Mark isolated weight quant nodes failed."), return ge::FAILED);
    if (setDtype != nullptr) {
        FUSION_PASS_CHECK(setDtype(graph, *pattern.cubeNode) != ge::SUCCESS,
                          OP_LOGE(STUB_NAME, "Set data type of nodes failed."), return ge::FAILED);
    }
    FUSION_PASS_CHECK(ChangeQuantNodeEdge(graph, pattern, result) != ge::SUCCESS,
                      OP_LOGE(STUB_NAME, "Change quant node edge failed."), return ge::FAILED);
    FUSION_PASS_CHECK(ChangeDequantNodeEdge(graph, pattern, result) != ge::SUCCESS,
                      OP_LOGE(STUB_NAME, "Change dequant node edge failed."), return ge::FAILED);
    return ge::SUCCESS;
}
} // namespace BiasOptQuantRollbackStub
} // namespace Conv
} // namespace NN
} // namespace Ops

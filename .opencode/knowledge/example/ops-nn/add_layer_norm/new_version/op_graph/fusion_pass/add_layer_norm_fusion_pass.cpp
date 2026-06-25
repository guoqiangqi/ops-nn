/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "common/inc/error_util.h"
#include "add_layer_norm_fusion_pass.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "add_layer_norm_utils.h"

using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief Define fusion AddLayerNorm pattern (with bias)
 * @details Only support 910_93 and Ascend950
*              Add                                               Add
 *              |                                                 |
 *             Add                                               Add
 *              |                                                 |
 *             Cast      ==>    AddLayerNorm(with bias)          Cast    ====>  AddLayerNorm(with bias)
 *              |                                               /    \                   |
 *           LayerNorm                                     LayerNorm  op               cast
 *              |                                              |                         |
 *            Cast                                             Cast                     op
 *            场景一                                                          场景二
 */
namespace ops {
namespace {
const std::string kPassName = "AddLayerNormFusionPass";
const std::string kPatternOutputCast = "Cast1";
const std::string kPatternOutputAdd = "Add2";
const int64_t kLayerNormCaptureIdx = 0l;
const int64_t kAdd1CaptureIdx = 1l;
const int64_t kAdd2CaptureIdx = 2l;
const int64_t kCast1CaptureIdx = 3l;

PatternUniqPtr MakePatternForLayernorm(bool makeCast1AsOutput, bool makeAdd2AsOutput, bool biasFirst, bool addFirst)
{
    std::string patternName = makeCast1AsOutput ? kPassName + "Cast1" : kPassName;
    patternName = makeAdd2AsOutput ? patternName + "Add2" : patternName;
    patternName = biasFirst ? patternName + "BiasFirst" : patternName + "BiasSecond";
    patternName = addFirst ? patternName + "AddFirst" : patternName + "AddSecond";
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
    auto [x1, x2, gamma, beta, bias] = graphBuilder.CreateInputs<5>();
    auto add1 = biasFirst ? bias + x2 : x2 + bias;
    auto add2 = addFirst ? add1 + x1 : x1 + add1;
    auto cast1 = es::Cast(add2, DT_FLOAT);
    auto [y, mean, variance] = es::LayerNorm(cast1, gamma, beta);
    y = es::Cast(y, DT_FLOAT16);
    std::vector outputs{y, mean, variance};
    if (makeCast1AsOutput) outputs.emplace_back(cast1);
    if (makeAdd2AsOutput) outputs.emplace_back(add2);
    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*mean.GetProducer(), 0})
        .CaptureTensor({*add1.GetProducer(), 0})
        .CaptureTensor({*add2.GetProducer(), 0})
        .CaptureTensor({*cast1.GetProducer(), 0});
    return pattern;
}

PatternUniqPtr MakePatternForLayernormV3(bool makeCast1AsOutput, bool makeAdd2AsOutput, bool biasFirst, bool addFirst)
{
    std::string patternName = makeCast1AsOutput ? kPassName + "V3Cast1" : kPassName + "V3";
    patternName = makeAdd2AsOutput ? patternName + "Add2" : patternName;
    patternName = biasFirst ? patternName + "BiasFirst" : patternName + "BiasSecond";
    patternName = addFirst ? patternName + "AddFirst" : patternName + "AddSecond";
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
    auto [x1, x2, gamma, beta, bias] = graphBuilder.CreateInputs<5>();
    auto add1 = biasFirst ? bias + x2 : x2 + bias;
    auto add2 = addFirst ? add1 + x1 : x1 + add1;
    auto cast1 = es::Cast(add2, DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV3(cast1, gamma, beta);
    y = es::Cast(y, DT_FLOAT16);
    std::vector outputs{y, mean, rstd};

    if (makeCast1AsOutput) outputs.emplace_back(cast1);
    if (makeAdd2AsOutput) outputs.emplace_back(add2);
    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*mean.GetProducer(), 0})
        .CaptureTensor({*add1.GetProducer(), 0})
        .CaptureTensor({*add2.GetProducer(), 0})
        .CaptureTensor({*cast1.GetProducer(), 0});
    return pattern;
}

bool IsTargetPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platformInfo.str_info.short_soc_version;
    bool isPlatform910_93 = (soc == "Ascend910_93");
    bool isPlatform950 = (soc == "Ascend950");
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    if (!isPlatform910_93 && !isPlatform950) {
        OPS_LOG_D(kPassName.c_str(), "Platform is not support, only work on Ascend950 or Ascend910_93.");
        return false;
    }
    return true;
}

bool IsBeginNormAxisRight(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo layerNormNode;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kLayerNormCaptureIdx, layerNormNode) != SUCCESS, false, kPassName.c_str(),
        "get Layernorm node failed.");
    NodeIo add2Node;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kAdd2CaptureIdx, add2Node) != SUCCESS, false, kPassName.c_str(),
        "get Add2 node failed.");
    int64_t beginNormAxis;
    layerNormNode.node.GetAttr("begin_norm_axis", beginNormAxis);
    TensorDesc add2Input0TensorDesc;
    add2Node.node.GetInputDesc(0, add2Input0TensorDesc);
    int64_t x1LastDim = static_cast<int64_t>(add2Input0TensorDesc.GetShape().GetDimNum()) - 1;
    bool isAxisLastDim = (beginNormAxis == -1) || (beginNormAxis == x1LastDim);
    if (!isAxisLastDim) {
        OPS_LOG_D(
            kPassName.c_str(), "begin_norm_axis must be -1 or last axis, begin_norm_axis = %d, x1_last_dim = %d.",
            beginNormAxis, x1LastDim);
        return false;
    }
    return true;
}

bool IsAdd1InputValid(const GNode& add1Node, const AscendString& add1NodeName)
{
    TensorDesc add1Input0Desc;
    add1Node.GetInputDesc(0, add1Input0Desc);
    TensorDesc add1Input1Desc;
    add1Node.GetInputDesc(1, add1Input1Desc);
    // check shape
    Shape add1Input0Shape = add1Input0Desc.GetShape();
    Shape add1Input1Shape = add1Input1Desc.GetShape();
    if (add1Input0Shape.GetDims() == add1Input1Shape.GetDims()) {
        OPS_LOG_D(kPassName.c_str(), "%s not support element-wise add.", add1NodeName.GetString());
        return false;
    }
    if (IsScaler(add1Input0Shape) || IsScaler(add1Input1Shape)) {
        OPS_LOG_D(kPassName.c_str(), "%s inputs not support scaler", add1NodeName.GetString());
        return false;
    }
    if (IsDynamicShape(add1Input0Shape) || IsDynamicShape(add1Input1Shape)) {
        OPS_LOG_D(kPassName.c_str(), "%s not support dynamic input", add1NodeName.GetString());
        return false;
    }
    if (add1Input0Shape.GetDims().back() != add1Input1Shape.GetDims().back()) {
        OPS_LOG_D(kPassName.c_str(), "Only support %s inputs have same last dim", add1NodeName.GetString());
        return false;
    }
    // check dtype
    if (!((add1Input0Desc.GetDataType() == add1Input1Desc.GetDataType()) &&
          ((add1Input0Desc.GetDataType() == DT_FLOAT16) || (add1Input0Desc.GetDataType() == DT_BF16)))) {
        OPS_LOG_D(
            kPassName.c_str(),
            "Only support %s inputs have same dtype and must be fp16/bf16, but now input0_dtype is %d, input1_dtype is %d",
            add1NodeName.GetString(), add1Input0Desc.GetDataType(), add1Input1Desc.GetDataType());
        return false;
    }
    return true;
}

bool IsLayerNormInputValid(
    const GNode& add1Node, const GNode& layerNormNode, const AscendString& layerNormNodeName)
{
    TensorDesc add1Input0Desc;
    add1Node.GetInputDesc(0, add1Input0Desc);
    TensorDesc layerNormInput1Desc;
    layerNormNode.GetInputDesc(1, layerNormInput1Desc);
    TensorDesc layerNormInput2Desc;
    layerNormNode.GetInputDesc(2, layerNormInput2Desc);
    // check shape
    Shape layerNormInput1Shape = layerNormInput1Desc.GetShape();
    Shape layerNormInput2Shape = layerNormInput2Desc.GetShape();
    if ((layerNormInput1Shape.GetDimNum() != 1) ||
        !(layerNormInput1Shape.GetDimNum() == layerNormInput2Shape.GetDimNum())) {
        OPS_LOG_D(
            kPassName.c_str(), "%s only support gamma/beta shape is one dim, and be equal.",
            layerNormNodeName.GetString());
        return false;
    }
    if (IsDynamicShape(layerNormInput1Shape)) {
        OPS_LOG_D(kPassName.c_str(), "%s only support static shape input.", layerNormNodeName.GetString());
        return false;
    }
    if (layerNormInput1Shape.GetDim(0) != add1Input0Desc.GetShape().GetDims().back()) {
        OPS_LOG_D(
            kPassName.c_str(), "%s only support gamma/beta last dim same with add_input.",
            layerNormNodeName.GetString());
        return false;
    }
    // check dtype
    if (!(layerNormInput1Desc.GetDataType() == layerNormInput2Desc.GetDataType() && layerNormInput1Desc.
          GetDataType() == DT_FLOAT)) {
        OPS_LOG_D(
            kPassName.c_str(), "%s only support gamma/beta fp32, but now gamma_dtype is %d, beta_dtype is %d",
            layerNormNodeName.GetString(), layerNormInput1Desc.GetDataType(),
            layerNormInput2Desc.GetDataType());
        return false;
    }
    return true;
}

bool IsAllInputShapeAndDtypeValid(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo add1Output0;
    NodeIo add2Output0;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kAdd1CaptureIdx, add1Output0) != SUCCESS, false, kPassName,
        "Failed to GetCapture tensor");
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kAdd2CaptureIdx, add2Output0) != SUCCESS, false, kPassName,
        "Failed to GetCapture tensor");
    auto add1Node = add1Output0.node;
    auto add2Node = add2Output0.node;
    AscendString add1NodeName;
    add1Node.GetName(add1NodeName);
    AscendString add2NodeName;
    add2Node.GetName(add2NodeName);

    if (!IsAdd1InputValid(add1Node, add1NodeName)) {
        OPS_LOG_D(kPassName, "%s node input is invalid", add1NodeName.GetString());
        return false;
    }
    if (!IsAdd2InputValid(add1Node, add2Node, add1NodeName, add2NodeName, kPassName)) {
        OPS_LOG_D(kPassName, "%s node input is invalid", add2NodeName.GetString());
        return false;
    }

    NodeIo layerNormOutput;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kLayerNormCaptureIdx, layerNormOutput) != SUCCESS, false, kPassName,
        "Failed to get layernormv4");
    auto layerNormNode = layerNormOutput.node;
    AscendString layerNormNodeName;
    layerNormNode.GetName(layerNormNodeName);
    if (!IsLayerNormInputValid(add1Node, layerNormNode, layerNormNodeName)) {
        OPS_LOG_D(kPassName, "%s shape/dtype invalid", layerNormNodeName.GetString());
        return false;
    }
    return true;
}

} // namespace

std::vector<PatternUniqPtr> AddLayerNormFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;
    // 传入所有情况的bool值
    for (int i = 0; i < 16; ++i) {
        patternGraphs.emplace_back(MakePatternForLayernorm((i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0));
        patternGraphs.emplace_back(MakePatternForLayernormV3((i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0));
    }
    return patternGraphs;
}

bool AddLayerNormFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for AddLayerNormFusionPass");

    if (!IsTargetPlatform()) {
        OPS_LOG_D(kPassName.c_str(), "Check platform fail");
        return false;
    }
    if (!IsBeginNormAxisRight(matchResult)) {
        OPS_LOG_D(kPassName.c_str(), "Check all attr fail");
        return false;
    }
    if (!IsAllInputShapeAndDtypeValid(matchResult)) {
        OPS_LOG_D(kPassName.c_str(), "Check all input shape and dtype fail");
        return false;
    }
    if (IsCast1HasControlEdge(matchResult, kCast1CaptureIdx, kPassName)) {
        return false;
    }
    NodeIo layerNormOutput;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kLayerNormCaptureIdx, layerNormOutput) != SUCCESS, false, kPassName,
        "Failed to get layernorm in meetrequirements");
    auto yOutputNodes = layerNormOutput.node.GetOutDataNodesAndPortIndexs(0);
    if (yOutputNodes.size() != 1) {
        return false;
    }
    return true;
}

GraphUniqPtr AddLayerNormFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for AddLayerNormFusionPass");
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto rX1 = replaceGraphBuilder.CreateInput(
        0, "x1", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(
        1, "x2", inputDtypes[1], inputFormats[1], inputShapes[1].GetDims());
    auto rGamma = replaceGraphBuilder.CreateInput(
        2, "gamma", inputDtypes[2], inputFormats[2], inputShapes[2].GetDims());
    auto rBeta = replaceGraphBuilder.CreateInput(
        3, "beta", inputDtypes[3], inputFormats[3], inputShapes[3].GetDims());
    auto rBias = replaceGraphBuilder.CreateInput(
        4, "bias", inputDtypes[4], inputFormats[4], inputShapes[4].GetDims());

    NodeIo layerNormNode;
    if (matchResult->GetCapturedTensor(kLayerNormCaptureIdx, layerNormNode) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "get layernorm node failed.");
    }
    float32_t attrEpsilon;
    layerNormNode.node.GetAttr("epsilon", attrEpsilon);
    auto addlayernorm = es::AddLayerNorm(rX1, rX2, rGamma, rBeta, rBias, attrEpsilon, true);

    GNode addlayernormNode = *addlayernorm.y.GetProducer();
    auto layernormNodeFormat = inputFormats[2];
    UpdateAddLayerNormFormat(layernormNodeFormat, addlayernormNode);

    std::vector<es::EsTensorHolder> replaceOutputs = {addlayernorm.y, addlayernorm.mean, addlayernorm.rstd};
    std::vector<SubgraphOutput> subgraphOutputs;
    matchResult->ToSubgraphBoundary()->GetAllOutputs(subgraphOutputs);
    AscendString patternName;
    matchResult->GetPatternGraph().GetName(patternName);
    std::string patternNameStr = patternName.GetString();
    if (patternNameStr.find(kPatternOutputAdd) != std::string::npos) {
        replaceOutputs.emplace_back(addlayernorm.x);
    }
    if (patternNameStr.find(kPatternOutputCast) != std::string::npos) {
        replaceOutputs.emplace_back(es::Cast(addlayernorm.x, DT_FLOAT));
    }
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset(replaceOutputs);
    // infershape
    if (InferShape(replaceGraph, subgraphInputs, kPassName) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }
    return std::move(replaceGraph);
}

REG_FUSION_PASS(AddLayerNormFusionPass).Stage(CustomPassStage::kAfterInferShape);
} // namespace ops

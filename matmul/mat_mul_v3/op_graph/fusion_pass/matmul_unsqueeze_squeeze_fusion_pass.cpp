/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_unsqueeze_squeeze_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "common/inc/error_util.h"
#include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "MatMulUnsqueezeSqueezeFusionPass";
constexpr int64_t kMaxInputNum = 4;
constexpr int32_t batchMatmulInputNum = 3;
constexpr int64_t kUnsqueezeAxisX1 = 0;
constexpr int64_t kUnsqueezeAxisX2 = 1;
constexpr char kOpTypeAscendDequant[] = "AscendDequant";
constexpr int64_t kDequantSqueezeAxis = 1;
constexpr int64_t kDequantScaleInputIdxInDequant = 1;
constexpr int64_t kMatmulCaptureIdx = 0;
constexpr int64_t kDequantCaptureIdx = 1;

EsTensorHolder CreateUnsqueezeNode(EsGraphBuilder& builder, const EsTensorHolder& input, int64_t axis)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    std::string nodeName = "unsqueeze_" + std::to_string(axis);
    auto node = CompliantNodeBuilder(graph)
                    .OpType("Unsqueeze")
                    .Name(nodeName.c_str())
                    .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({{"axes", CompliantNodeBuilder::kEsAttrRequired, "ListInt",
                                  CreateFrom(std::vector<int64_t>{axis})}})
                    .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);

    TensorDesc inDesc;
    input.GetProducer()->GetOutputDesc(input.GetProducerOutIndex(), inDesc);
    auto inDims = inDesc.GetShape().GetDims();
    inDims.insert(inDims.begin() + axis, 1);
    TensorDesc outDesc(Shape(inDims), inDesc.GetFormat(), inDesc.GetDataType());
    outDesc.SetOriginShape(Shape(inDims));
    outDesc.SetOriginFormat(inDesc.GetFormat());
    node.UpdateOutputDesc(0, outDesc);

    auto* yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return EsTensorHolder(yHolder);
}

EsTensorHolder CreateSqueezeNode(EsGraphBuilder& builder, const EsTensorHolder& input, int64_t axis)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = CompliantNodeBuilder(graph)
                    .OpType("Squeeze")
                    .Name("squeeze")
                    .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({{"axis", CompliantNodeBuilder::kEsAttrRequired, "ListInt",
                                  CreateFrom(std::vector<int64_t>{axis})}})
                    .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);

    TensorDesc inDesc;
    input.GetProducer()->GetOutputDesc(input.GetProducerOutIndex(), inDesc);
    auto inDims = inDesc.GetShape().GetDims();
    if (axis < static_cast<int64_t>(inDims.size())) {
        inDims.erase(inDims.begin() + axis);
    }
    TensorDesc outDesc(Shape(inDims), inDesc.GetFormat(), inDesc.GetDataType());
    outDesc.SetOriginShape(Shape(inDims));
    outDesc.SetOriginFormat(inDesc.GetFormat());
    node.UpdateOutputDesc(0, outDesc);

    auto* yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return EsTensorHolder(yHolder);
}

EsTensorHolder CreateAscendDequantNode(EsGraphBuilder& builder, const EsTensorHolder& input,
                                       const EsTensorHolder& deqScale, bool sqrtMode, bool reluFlag, int64_t dtype)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = CompliantNodeBuilder(graph)
                    .OpType(kOpTypeAscendDequant)
                    .Name("dequant")
                    .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"deq_scale", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({{"sqrt_mode", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(sqrtMode)},
                                 {"relu_flag", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(reluFlag)},
                                 {"dtype", CompliantNodeBuilder::kEsAttrOptional, "Int", CreateFrom(dtype)}})
                    .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *deqScale.GetProducer(), deqScale.GetProducerOutIndex(), node, 1);
    auto* yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return EsTensorHolder(yHolder);
}

void GetInputsInfo(const std::vector<SubgraphInput>& subgraphInputs, std::vector<Shape>& inputShapes,
                   std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        const auto& allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            continue;
        }
        auto matchNode = allInputs[0];
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
{
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        const auto& allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            continue;
        }
        auto matchNode = allInputs[0];
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

bool IsBatchMatMulType(const GNode& node)
{
    AscendString opType;
    if (node.GetType(opType) != GRAPH_SUCCESS) {
        return false;
    }
    return opType == kOpTypeBatchMatMul || opType == kOpTypeBatchMatMulV2;
}

bool GetMatchedNodeAttrs(const GNode& matchedMatmulNode, bool& isBatch, bool& transX1, bool& transX2)
{
    isBatch = IsBatchMatMulType(matchedMatmulNode);
    const char* transStrX1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transStrX2 = isBatch ? "adj_x2" : "transpose_x2";
    if (matchedMatmulNode.GetAttr(transStrX1, transX1) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX1);
        return false;
    }
    if (matchedMatmulNode.GetAttr(transStrX2, transX2) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX2);
        return false;
    }
    return true;
}

EsTensorHolder CreateReplaceInput(EsGraphBuilder& builder, int64_t idx, const char* name, const TensorDesc& srcDesc)
{
    auto input = builder.CreateInput(idx, name, srcDesc.GetDataType(), srcDesc.GetFormat(), srcDesc.GetShape().GetDims());
    GNode inputNode = *input.GetProducer();
    TensorDesc desc;
    inputNode.GetOutputDesc(0, desc);
    desc.SetDataType(srcDesc.GetDataType());
    desc.SetFormat(srcDesc.GetFormat());
    desc.SetShape(srcDesc.GetShape());
    desc.SetOriginShape(srcDesc.GetShape());
    desc.SetOriginFormat(srcDesc.GetFormat());
    inputNode.UpdateOutputDesc(0, desc);
    return input;
}

int64_t CreateReplaceInputs(const GNode& matchedMatmulNode, EsGraphBuilder& builder, EsTensorHolder replaceInput[])
{
    const char* inputNames[] = {"x1", "x2", "bias", "offset_w"};
    AscendString opTypeStr;
    matchedMatmulNode.GetType(opTypeStr);
    // 仅 BatchMatMul V1 无 offset_w（3 端口），其余算子均有 4 个 IR 端口
    bool hasOffsetW = (opTypeStr != kOpTypeBatchMatMul);
    int64_t irInputNum = hasOffsetW ? kMaxInputNum : batchMatmulInputNum;
    TensorDesc matchedInputDesc;
    int64_t createIdx = 0;
    for (int64_t idx = 0; idx < irInputNum; idx++) {
        if (matchedMatmulNode.GetInputDesc(idx, matchedInputDesc) != GRAPH_SUCCESS) {
            continue;
        }
        replaceInput[idx] = CreateReplaceInput(builder, createIdx, inputNames[idx], matchedInputDesc);
        createIdx++;
    }
    return createIdx;
}

int64_t CalcSqueezeAxis(size_t dimNumX1, size_t dimNumX2)
{
    size_t dimX1New = (dimNumX1 == 1) ? 2 : dimNumX1;
    size_t dimX2New = (dimNumX2 == 1) ? 2 : dimNumX2;
    size_t outputDim = std::max(dimX1New, dimX2New);
    if (dimNumX1 == 1) {
        return static_cast<int64_t>(outputDim) - 2;
    }
    return static_cast<int64_t>(outputDim) - 1;
}

bool IsSupportL0c2out(const PlatformInfo& platformInfo)
{
    return platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
           platformInfo.ai_core_intrinsic_dtype_map.end();
}

bool IsMatMulDequantScenario(const GNode& matchedMatmulNode, bool supportL0c2out)
{
    if (!supportL0c2out) {
        return false;
    }
    auto outNodes = matchedMatmulNode.GetOutDataNodesAndPortIndexs(0);
    if (outNodes.size() != 1 || outNodes[0].first == nullptr) {
        return false;
    }
    AscendString outType;
    if (outNodes[0].first->GetType(outType) != GRAPH_SUCCESS) {
        return false;
    }
    return outType == kOpTypeAscendDequant;
}

EsTensorHolder BuildDequantReplacement(EsGraphBuilder& builder, const GNode& matchedMatmulNode, const GNode& matchedDequantNode,
                                       const EsTensorHolder& rMatMul, bool bothOneDim, const TensorDesc& outputDesc,
                                       int64_t deqScaleIdx)
{
    TensorDesc deqScaleDesc;
    FUSION_PASS_CHECK(matchedDequantNode.GetInputDesc(kDequantScaleInputIdxInDequant, deqScaleDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get deq_scale input desc failed."), return nullptr);

    auto rDeqScale = CreateReplaceInput(builder, deqScaleIdx, "deq_scale", deqScaleDesc);

    bool sqrtMode = false;
    bool reluFlag = false;
    int64_t deqDtype = static_cast<int64_t>(DT_FLOAT16);
    matchedDequantNode.GetAttr("sqrt_mode", sqrtMode);
    matchedDequantNode.GetAttr("relu_flag", reluFlag);
    matchedDequantNode.GetAttr("dtype", deqDtype);

    auto rDequant = CreateAscendDequantNode(builder, rMatMul, rDeqScale, sqrtMode, reluFlag, deqDtype);

    if (!bothOneDim) {
        auto rY = CreateSqueezeNode(builder, rDequant, kDequantSqueezeAxis);
        rY.GetProducer()->UpdateOutputDesc(0, outputDesc);
        return rY;
    }
    rDequant.GetProducer()->UpdateOutputDesc(0, outputDesc);
    return rDequant;
}

PatternUniqPtr BuildDequantPattern(const std::string& patternName, const char* opType, int64_t inputCount)
{
    auto graphBuilder = EsGraphBuilder(patternName.c_str());
    auto x1 = graphBuilder.CreateInput(kX1InputIdx);
    auto x2 = graphBuilder.CreateInput(kX2InputIdx);

    EsTensorHolder bias = nullptr;
    EsTensorHolder offsetW = nullptr;
    int64_t inputIdx = kBiasInputIdx;
    if (inputCount >= 3) {
        bias = graphBuilder.CreateInput(inputIdx++);
    }
    if (inputCount >= 4) {
        offsetW = graphBuilder.CreateInput(inputIdx++);
    }
    auto matmulY = CreateMatMulLikeNode(graphBuilder, opType, x1, x2, bias, offsetW);

    auto deqScale = graphBuilder.CreateInput(inputIdx);
    auto dequantY = CreateAscendDequantNode(graphBuilder, matmulY, deqScale, false, false,
                                            static_cast<int64_t>(DT_FLOAT16));

    auto graph = graphBuilder.BuildAndReset({dequantY});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*matmulY.GetProducer(), 0});
    pattern->CaptureTensor({*dequantY.GetProducer(), 0});
    return pattern;
}

std::vector<PatternUniqPtr> BuildDequantPatterns(const std::string& prefix)
{
    struct DequantOpConfig {
        const char* suffix;
        const char* opType;
        int64_t maxInputCount;
    };
    const DequantOpConfig opConfigs[] = {
        {"_matmul", kOpTypeMatMul, kMaxInputNum},
        {"_matmulv2", kOpTypeMatMulV2, kMaxInputNum},
        {"_batchmatmul", kOpTypeBatchMatMul, batchMatmulInputNum},
        {"_batchmatmulv2", kOpTypeBatchMatMulV2, kMaxInputNum},
    };
    std::vector<PatternUniqPtr> patterns;
    for (const auto& opCfg : opConfigs) {
        for (int64_t inputCount = 2; inputCount <= opCfg.maxInputCount; inputCount++) {
            patterns.emplace_back(BuildDequantPattern(
                prefix + opCfg.suffix + "_" + std::to_string(inputCount) + "in_dequant",
                opCfg.opType, inputCount));
        }
    }
    return patterns;
}

} // namespace

std::vector<PatternUniqPtr> MatMulUnsqueezeSqueezeFusionPass::Patterns()
{
    using PatternBuilder = std::vector<PatternUniqPtr>(*)(const std::string&);
    const PatternBuilder builders[] = {BuildDequantPatterns, BuildMatMulPatterns, BuildMatMulV2Patterns,
                                       BuildBatchMatMulPatterns, BuildBatchMatMulV2Patterns};
    std::vector<PatternUniqPtr> patternGraphs;
    for (auto builder : builders) {
        auto result = builder("pattern");
        patternGraphs.insert(patternGraphs.end(), std::make_move_iterator(result.begin()),
                             std::make_move_iterator(result.end()));
    }
    return patternGraphs;
}

bool MatMulUnsqueezeSqueezeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulUnsqueezeSqueezeFusionPass MeetRequirements.");
    if (GetGeCompilerVersionNum() < 90000000) {
        OPS_LOG_D(kPassName, "GE runtime < 9.0.0, skip fusion (compat empty run).");
        return false;
    }
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kMatmulCaptureIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor."), return false);
    GNode matchedMatmulNode = nodeIo.node;

    NodeIo dequantIo;
    isDequant_ = matchResult->GetCapturedTensor(kDequantCaptureIdx, dequantIo) == SUCCESS;
    if (isDequant_) {
        matchedDequantNode_ = dequantIo.node;
    }

    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
                          platformInfo, optionalInfo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Get platform_info failed."), return false);
    bool isDequantScenario = IsMatMulDequantScenario(matchedMatmulNode, IsSupportL0c2out(platformInfo));
    if (isDequant_ != isDequantScenario) {
        return false;
    }

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX1InputIdx, x1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x1 input desc failed."), return false);
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX2InputIdx, x2Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x2 input desc failed."), return false);
    FUSION_PASS_CHECK(matchedMatmulNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output desc failed."), return false);

    size_t dimNumX1 = x1Desc.GetShape().GetDimNum();
    size_t dimNumX2 = x2Desc.GetShape().GetDimNum();
    size_t dimNumY = outputDesc.GetShape().GetDimNum();
    if (dimNumX1 != 1 && dimNumX2 != 1) {
        OPS_LOG_D(kPassName, "Neither x1 nor x2 is 1-dim, skip fusion. dimX1=%zu dimX2=%zu dimY=%zu", dimNumX1, dimNumX2,
                  dimNumY);
        return false;
    }

    return true;
}

GraphUniqPtr MatMulUnsqueezeSqueezeFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulUnsqueezeSqueezeFusionPass Replacement.");
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kMatmulCaptureIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor in Replacement."), return nullptr);
    GNode matchedMatmulNode = nodeIo.node;

    AscendString opTypeStr;
    FUSION_PASS_CHECK(matchedMatmulNode.GetType(opTypeStr) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get op type."), return nullptr);
    const char* opType = opTypeStr.GetString();

    bool isBatch = false;
    bool transX1 = false;
    bool transX2 = false;
    FUSION_PASS_CHECK(!GetMatchedNodeAttrs(matchedMatmulNode, isBatch, transX1, transX2),
                      OPS_LOG_E(kPassName, "Get matched node attrs failed."), return nullptr);

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX1InputIdx, x1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x1 input desc failed."), return nullptr);
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX2InputIdx, x2Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x2 input desc failed."), return nullptr);
    FUSION_PASS_CHECK(matchedMatmulNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output desc failed."), return nullptr);

    size_t dimNumX1 = x1Desc.GetShape().GetDimNum();
    size_t dimNumX2 = x2Desc.GetShape().GetDimNum();
    bool bothOneDim = (dimNumX1 == 1 && dimNumX2 == 1);

    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);
    FUSION_PASS_CHECK(inputDtypes.size() < 2,
                      OPS_LOG_E(kPassName, "inputDtypes size[%zu] less than 2.", inputDtypes.size()), return nullptr);

    auto builder = es::EsGraphBuilder("replacement");

    EsTensorHolder replaceInput[kMaxInputNum] = {nullptr, nullptr, nullptr, nullptr};
    int64_t nextInputIdx = CreateReplaceInputs(matchedMatmulNode, builder, replaceInput);

    EsTensorHolder rX1 = replaceInput[kX1InputIdx];
    EsTensorHolder rX2 = replaceInput[kX2InputIdx];
    EsTensorHolder rBias = replaceInput[kBiasInputIdx];
    EsTensorHolder rOffsetW = replaceInput[kOffsetWInputIdx];

    if (dimNumX1 == 1) {
        rX1 = CreateUnsqueezeNode(builder, rX1, kUnsqueezeAxisX1);
    }
    if (dimNumX2 == 1) {
        rX2 = CreateUnsqueezeNode(builder, rX2, kUnsqueezeAxisX2);
    }

    auto rMatMul = CreateMatMulLikeNode(builder, opType, rX1, rX2, rBias, rOffsetW);
    GNode matmulNode = *rMatMul.GetProducer();

    TensorDesc unsqueezedX1Desc;
    rX1.GetProducer()->GetOutputDesc(rX1.GetProducerOutIndex(), unsqueezedX1Desc);
    TensorDesc unsqueezedX2Desc;
    rX2.GetProducer()->GetOutputDesc(rX2.GetProducerOutIndex(), unsqueezedX2Desc);
    TensorDesc matmulOutDesc;
    matmulOutDesc.SetDataType(unsqueezedX1Desc.GetDataType());
    matmulOutDesc.SetFormat(unsqueezedX1Desc.GetFormat());
    matmulOutDesc.SetOriginFormat(unsqueezedX1Desc.GetFormat());
    auto x1Dims = unsqueezedX1Desc.GetShape().GetDims();
    auto x2Dims = unsqueezedX2Desc.GetShape().GetDims();
    std::vector<int64_t> matmulOutDims;
    if (isBatch) {
        size_t batchLen = std::max(x1Dims.size(), x2Dims.size()) - 2;
        for (size_t i = 0; i < batchLen; i++) {
            int64_t dim1 = (i + 2 < x1Dims.size()) ? x1Dims[i] : 1;
            int64_t dim2 = (i + 2 < x2Dims.size()) ? x2Dims[i] : 1;
            matmulOutDims.push_back(std::max(dim1, dim2));
        }
        matmulOutDims.push_back(transX1 ? x1Dims.back() : x1Dims[x1Dims.size() - 2]);
        matmulOutDims.push_back(transX2 ? x2Dims[x2Dims.size() - 2] : x2Dims.back());
    } else {
        matmulOutDims = {x1Dims[0], transX2 ? x2Dims[0] : x2Dims[1]};
    }
    matmulOutDesc.SetShape(Shape(matmulOutDims));
    matmulOutDesc.SetOriginShape(Shape(matmulOutDims));
    matmulNode.UpdateOutputDesc(0, matmulOutDesc);

    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";
    matmulNode.SetAttr(transAttr1, transX1);
    matmulNode.SetAttr(transAttr2, transX2);
    CopyOtherAttrs(matchedMatmulNode, matmulNode, kPassName);

    EsTensorHolder rY = rMatMul;
    if (isDequant_) {
        rY = BuildDequantReplacement(builder, matchedMatmulNode, matchedDequantNode_, rMatMul, bothOneDim, outputDesc,
                                     nextInputIdx);
        FUSION_PASS_CHECK(rY.GetCTensorHolder() == nullptr,
                          OPS_LOG_E(kPassName, "Build dequant replacement failed."), return nullptr);
    } else if (!bothOneDim && (dimNumX1 == 1 || dimNumX2 == 1)) {
        rY = CreateSqueezeNode(builder, rMatMul, CalcSqueezeAxis(dimNumX1, dimNumX2));
        rY.GetProducer()->UpdateOutputDesc(0, outputDesc);
    } else {
        TensorDesc both1dOutputDesc = outputDesc;
        both1dOutputDesc.SetShape(Shape({1, 1}));
        both1dOutputDesc.SetOriginShape(Shape({1, 1}));
        matmulNode.UpdateOutputDesc(0, both1dOutputDesc);
    }

    GraphUniqPtr replaceGraph = builder.BuildAndReset({rY});
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName, "InferShape failed.");
        return nullptr;
    }

    return replaceGraph;
}

REG_FUSION_PASS(MatMulUnsqueezeSqueezeFusionPass).Stage(GetCompatPassStage());

} // namespace ops

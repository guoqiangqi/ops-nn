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

void CreateReplaceInputs(const GNode& matchedMatmulNode, EsGraphBuilder& builder, EsTensorHolder replaceInput[])
{
    const char* inputNames[] = {"x1", "x2", "bias", "offset_w"};
    TensorDesc matchedInputDesc;
    int32_t inputNum = static_cast<int32_t>(matchedMatmulNode.GetInputsSize());
    int64_t createIdx = 0;
    for (int32_t idx = 0; idx < inputNum && idx < kMaxInputNum; idx++) {
        if (matchedMatmulNode.GetInputDesc(idx, matchedInputDesc) != GRAPH_SUCCESS) {
            continue;
        }
        replaceInput[idx] = CreateReplaceInput(builder, createIdx, inputNames[idx], matchedInputDesc);
        createIdx++;
    }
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
                                       const EsTensorHolder& rMatMul, bool bothOneDim, const TensorDesc& outputDesc)
{
    TensorDesc deqScaleDesc;
    FUSION_PASS_CHECK(matchedDequantNode.GetInputDesc(kDequantScaleInputIdxInDequant, deqScaleDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get deq_scale input desc failed."), return nullptr);

    int64_t deqScaleIdx = static_cast<int64_t>(matchedMatmulNode.GetInputsSize());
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

PatternUniqPtr BuildDequantPattern(const std::string& patternName, const char* opType, bool hasBias, bool hasOffsetW)
{
    auto graphBuilder = EsGraphBuilder(patternName.c_str());
    auto x1 = graphBuilder.CreateInput(kX1InputIdx);
    auto x2 = graphBuilder.CreateInput(kX2InputIdx);

    EsTensorHolder bias = nullptr;
    EsTensorHolder offsetW = nullptr;
    int64_t inputIdx = kBiasInputIdx;
    if (hasBias) {
        bias = graphBuilder.CreateInput(inputIdx++);
    }
    if (hasOffsetW) {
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
    struct DequantPatternConfig {
        const char* suffix;
        const char* opType;
        bool hasBias;
        bool hasOffsetW;
    };
    const DequantPatternConfig configs[] = {
        {"_matmul_dequant", kOpTypeMatMul, false, false},
        {"_matmul_bias_dequant", kOpTypeMatMul, true, false},
        {"_matmulv2_dequant", kOpTypeMatMulV2, false, false},
        {"_matmulv2_bias_dequant", kOpTypeMatMulV2, true, false},
        {"_matmulv2_offsetw_dequant", kOpTypeMatMulV2, false, true},
        {"_matmulv2_bias_offsetw_dequant", kOpTypeMatMulV2, true, true},
        {"_batchmatmul_dequant", kOpTypeBatchMatMul, false, false},
        {"_batchmatmulv2_dequant", kOpTypeBatchMatMulV2, false, false},
        {"_batchmatmulv2_bias_dequant", kOpTypeBatchMatMulV2, true, false},
        {"_batchmatmulv2_offsetw_dequant", kOpTypeBatchMatMulV2, false, true},
        {"_batchmatmulv2_bias_offsetw_dequant", kOpTypeBatchMatMulV2, true, true},
    };
    std::vector<PatternUniqPtr> patterns;
    for (const auto& cfg : configs) {
        patterns.emplace_back(
            BuildDequantPattern(prefix + cfg.suffix, cfg.opType, cfg.hasBias, cfg.hasOffsetW));
    }
    return patterns;
}

void AppendPatterns(std::vector<PatternUniqPtr>& dst, std::vector<PatternUniqPtr>&& src)
{
    dst.insert(dst.end(), std::make_move_iterator(src.begin()), std::make_move_iterator(src.end()));
}

} // namespace

std::vector<PatternUniqPtr> MatMulUnsqueezeSqueezeFusionPass::Patterns()
{
    using PatternBuilder = std::vector<PatternUniqPtr>(*)(const std::string&);
    const PatternBuilder builders[] = {BuildDequantPatterns, BuildMatMulPatterns, BuildMatMulV2Patterns,
                                       BuildBatchMatMulPatterns, BuildBatchMatMulV2Patterns};
    std::vector<PatternUniqPtr> patternGraphs;
    for (auto builder : builders) {
        AppendPatterns(patternGraphs, builder("pattern"));
    }
    return patternGraphs;
}

bool MatMulUnsqueezeSqueezeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulUnsqueezeSqueezeFusionPass MeetRequirements.");
    FUSION_PASS_CHECK(!IsDav3510Platform(kPassName),
                      OPS_LOG_D(kPassName, "Current platform is not Dav3510, skip this fusion pass."), return false);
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
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX1InputIdx, x1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x1 input desc failed."), return false);
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX2InputIdx, x2Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x2 input desc failed."), return false);

    size_t dimNumX1 = x1Desc.GetShape().GetDimNum();
    size_t dimNumX2 = x2Desc.GetShape().GetDimNum();
    if (dimNumX1 != 1 && dimNumX2 != 1) {
        OPS_LOG_D(kPassName, "Neither x1 nor x2 is 1-dim, skip fusion.");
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
    CreateReplaceInputs(matchedMatmulNode, builder, replaceInput);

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

    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";
    matmulNode.SetAttr(transAttr1, transX1);
    matmulNode.SetAttr(transAttr2, transX2);
    CopyOtherAttrs(matchedMatmulNode, matmulNode, kPassName);

    EsTensorHolder rY = rMatMul;
    if (isDequant_) {
        rY = BuildDequantReplacement(builder, matchedMatmulNode, matchedDequantNode_, rMatMul, bothOneDim, outputDesc);
        FUSION_PASS_CHECK(rY.GetCTensorHolder() == nullptr,
                          OPS_LOG_E(kPassName, "Build dequant replacement failed."), return nullptr);
    } else if (!bothOneDim && (dimNumX1 == 1 || dimNumX2 == 1)) {
        rY = CreateSqueezeNode(builder, rMatMul, CalcSqueezeAxis(dimNumX1, dimNumX2));
        rY.GetProducer()->UpdateOutputDesc(0, outputDesc);
    } else {
        matmulNode.UpdateOutputDesc(0, outputDesc);
    }

    GraphUniqPtr replaceGraph = builder.BuildAndReset({rY});
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName, "InferShape failed.");
        return nullptr;
    }

    return replaceGraph;
}

REG_FUSION_PASS(MatMulUnsqueezeSqueezeFusionPass)
    .Stage(IsDav3510Platform(kPassName) ? CustomPassStage::kCompatibleInherited : CustomPassStage::kAfterInferShape);

} // namespace ops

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

constexpr int32_t kMatMulIrInputNum = 3;
constexpr int32_t kBatchMatMulIrInputNum = 2;

int64_t GetIrInputNum(const GNode& node)
{
    AscendString opType;
    if (node.GetType(opType) != GRAPH_SUCCESS) {
        return kMaxInputNum;
    }
    if (opType == kOpTypeMatMul) {
        return std::max(static_cast<int64_t>(node.GetInputsSize()), static_cast<int64_t>(kMatMulIrInputNum));
    }
    if (opType == kOpTypeBatchMatMul) {
        return std::max(static_cast<int64_t>(node.GetInputsSize()), static_cast<int64_t>(kBatchMatMulIrInputNum));
    }
    return kMaxInputNum;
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

TensorDesc CalcMatMulOutputDesc(size_t dimNumX1, size_t dimNumX2, bool bothOneDim, const TensorDesc& srcOutputDesc)
{
    TensorDesc matmulOutDesc;
    matmulOutDesc.SetDataType(srcOutputDesc.GetDataType());
    matmulOutDesc.SetFormat(srcOutputDesc.GetFormat());
    matmulOutDesc.SetOriginFormat(srcOutputDesc.GetOriginFormat());

    auto matmulOutDims = srcOutputDesc.GetShape().GetDims();
    if (bothOneDim) {
        matmulOutDims = {1, 1};
    } else if (dimNumX1 == 1) {
        matmulOutDims.insert(matmulOutDims.cend() - 1, 1);
    } else if (dimNumX2 == 1) {
        matmulOutDims.insert(matmulOutDims.cend(), 1);
    }
    matmulOutDesc.SetShape(Shape(matmulOutDims));
    matmulOutDesc.SetOriginShape(Shape(matmulOutDims));
    return matmulOutDesc;
}

EsTensorHolder CreateReplaceInput(EsGraphBuilder& builder, int64_t idx, const char* name, const TensorDesc& srcDesc)
{
    auto input = builder.CreateInput(idx, name, srcDesc.GetDataType(), srcDesc.GetFormat(),
                                     srcDesc.GetShape().GetDims());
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
    int64_t irInputNum = GetIrInputNum(matchedMatmulNode);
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

EsTensorHolder BuildDequantReplacement(EsGraphBuilder& builder, const GNode& matchedDequantNode,
                                       const EsTensorHolder& rMatMul, int64_t deqScaleIdx)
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
    CopyOtherAttrs(matchedDequantNode, *rDequant.GetProducer(), kPassName);

    TensorDesc dequantOutDesc;
    FUSION_PASS_CHECK(matchedDequantNode.GetOutputDesc(0, dequantOutDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get dequant output desc failed."), return nullptr);
    auto dequantOutDims = dequantOutDesc.GetShape().GetDims();
    dequantOutDims.insert(dequantOutDims.cend(), 1);
    dequantOutDesc.SetShape(Shape(dequantOutDims));
    dequantOutDesc.SetOriginShape(Shape(dequantOutDims));
    rDequant.GetProducer()->UpdateOutputDesc(0, dequantOutDesc);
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
                prefix + opCfg.suffix + "_" + std::to_string(inputCount) + "in_dequant", opCfg.opType, inputCount));
        }
    }
    return patterns;
}

} // namespace

std::vector<PatternUniqPtr> MatMulUnsqueezeSqueezeFusionPass::Patterns()
{
    using PatternBuilder = std::vector<PatternUniqPtr> (*)(const std::string&);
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

    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        OPS_LOG_E(kPassName, "Get platform_info failed."), return false);
    bool isDequant = IsMatMulDequantScenario(matchedMatmulNode, IsSupportL0c2out(platformInfo));
    // 非 dequant pattern 只有 captureIdx=0，dequant pattern 有 captureIdx=0和1
    // 用 GetMatchedNodes 数量判断 pattern 类型，避免在非 dequant pattern 上访问不存在的 capture
    auto matchedNodes = matchResult->GetMatchedNodes();
    bool isDequantPattern = matchedNodes.size() > 1;
    if (isDequant != isDequantPattern) {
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
    if (dimNumX1 != 1 && dimNumX2 != 1 && dimNumY != 1) {
        OPS_LOG_D(kPassName,
                  "Neither x1 nor x2 is 1-dim and output is not 1-dim, skip fusion. dimX1=%zu dimX2=%zu dimY=%zu",
                  dimNumX1, dimNumX2, dimNumY);
        return false;
    }
    if (dimNumY == 1 && dimNumX1 != 1 && dimNumX2 != 1 && !isDequant) {
        OPS_LOG_D(kPassName, "Output is 1-dim but inputs are not 1-dim and no dequant, skip fusion.");
        return false;
    }

    return true;
}

GraphUniqPtr MatMulUnsqueezeSqueezeFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulUnsqueezeSqueezeFusionPass Replacement.");

    // 模块1: 获取匹配节点信息
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kMatmulCaptureIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor in Replacement."), return nullptr);
    GNode matchedMatmulNode = nodeIo.node;

    auto matchedNodes = matchResult->GetMatchedNodes();
    bool isDequant = matchedNodes.size() > 1;
    GNode matchedDequantNode;
    if (isDequant) {
        NodeIo dequantIo;
        FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kDequantCaptureIdx, dequantIo) != SUCCESS,
                          OPS_LOG_E(kPassName, "Failed to get dequant captured tensor."), return nullptr);
        matchedDequantNode = dequantIo.node;
    }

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

    // 模块2: 计算维度标志
    size_t dimNumX1 = x1Desc.GetShape().GetDimNum();
    size_t dimNumX2 = x2Desc.GetShape().GetDimNum();
    bool bothOneDim = (dimNumX1 == 1 && dimNumX2 == 1);
    bool needSqueeze = !bothOneDim && (dimNumX1 == 1 || dimNumX2 == 1);

    // 模块3: 创建替换输入 + subgraphInputs
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    auto builder = es::EsGraphBuilder("replacement");

    EsTensorHolder replaceInput[kMaxInputNum];
    int64_t nextInputIdx = CreateReplaceInputs(matchedMatmulNode, builder, replaceInput);

    // 模块4: 插入 Unsqueeze + 创建 MatMul 节点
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

    // 模块5: 手动设置 MatMul output desc + attrs
    matmulNode.UpdateOutputDesc(0, CalcMatMulOutputDesc(dimNumX1, dimNumX2, bothOneDim, outputDesc));

    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";
    matmulNode.SetAttr(transAttr1, transX1);
    matmulNode.SetAttr(transAttr2, transX2);
    CopyOtherAttrs(matchedMatmulNode, matmulNode, kPassName);

    // 模块6: 构建 dequant（若有）+ squeeze（若需要）
    //   squeeze 输入: isDequant ? dequant : matmul
    //   squeeze axis: isDequant ? kDequantSqueezeAxis : CalcSqueezeAxis(dimNumX1, dimNumX2)
    //     dequant output 末尾插1 → [N, 1]，squeeze axis=1 删末尾的1
    //     非 dequant: matmul output 按 unsqueeze 位置插1，squeeze axis 由 CalcSqueezeAxis 计算
    //   bothOneDim: 不插 squeeze，matmul output 已在模块5设为 {1,1}
    EsTensorHolder rY = rMatMul;
    if (isDequant) {
        rY = BuildDequantReplacement(builder, matchedDequantNode, rMatMul, nextInputIdx);
        FUSION_PASS_CHECK(rY.GetCTensorHolder() == nullptr, OPS_LOG_E(kPassName, "Build dequant replacement failed."),
                          return nullptr);
    }

    if (needSqueeze) {
        int64_t squeezeAxis = isDequant ? kDequantSqueezeAxis : CalcSqueezeAxis(dimNumX1, dimNumX2);
        rY = CreateSqueezeNode(builder, rY, squeezeAxis);
        rY.GetProducer()->UpdateOutputDesc(0, outputDesc);
    }

    // 模块7: 构建图 + InferShape
    GraphUniqPtr replaceGraph = builder.BuildAndReset({rY});
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName, "InferShape failed.");
        return nullptr;
    }

    return replaceGraph;
}

REG_FUSION_PASS(MatMulUnsqueezeSqueezeFusionPass).Stage(GetCompatPassStage());

} // namespace ops

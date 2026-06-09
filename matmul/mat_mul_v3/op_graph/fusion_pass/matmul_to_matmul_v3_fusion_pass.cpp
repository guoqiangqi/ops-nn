/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_to_matmul_v3_fusion_pass.h"

#include <cstdint>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "common/inc/error_util.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

#define FUSION_PASS_CHECK(condition, log_func, return_expr)                                                      \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
    do {                                                                                                         \
        if (condition) {                                                                                         \
            log_func;                                                                                            \
            return_expr;                                                                                         \
        }                                                                                                        \
    } while (0)

constexpr char kPassName[] = "MatMulToMatmulV3FusionPass";
constexpr int64_t kCaptureTensorIdx = 0;
constexpr int64_t kX1InputIdx = 0;
constexpr int64_t kX2InputIdx = 1;
constexpr int kBaseNodeNum = 2;

bool IsSupportL12BtBf16(const PlatformInfo& platformInfo)
{
    auto iter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l12bt");
    if (iter == platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    return std::find(iter->second.begin(), iter->second.end(), "bf16") != iter->second.end();
}

bool CheckInputDtype(const GNode& nodeMatmul)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    nodeMatmul.GetInputDesc(kX1InputIdx, x1Desc);
    nodeMatmul.GetInputDesc(kX2InputIdx, x2Desc);
    DataType x1Dtype = x1Desc.GetDataType();
    DataType x2Dtype = x2Desc.GetDataType();
    const std::vector<DataType> allowedDtypes = {DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT8};
    return std::find(allowedDtypes.begin(), allowedDtypes.end(), x1Dtype) != allowedDtypes.end() &&
           std::find(allowedDtypes.begin(), allowedDtypes.end(), x2Dtype) != allowedDtypes.end();
}

bool CopyOtherAttrs(const GNode& matchedNode, GNode& v3Node)
{
    int64_t opImplModeEnum = 0;
    if (matchedNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_impl_mode_enum", opImplModeEnum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_impl_mode_enum failed."), return false);
    } else {
        OPS_LOG_W(kPassName, "Get _op_impl_mode_enum failed.");
    }

    AscendString userLabel;
    if (matchedNode.GetAttr("_user_stream_label", userLabel) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_user_stream_label", userLabel) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _user_stream_label failed."), return false);
    }

    AscendString streamPriority;
    if (matchedNode.GetAttr("_user_stream_priority", streamPriority) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_user_stream_priority", streamPriority) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _user_stream_priority failed."), return false);
    }

    AscendString scopeId;
    if (matchedNode.GetAttr("_super_kernel_scope", scopeId) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_super_kernel_scope", scopeId) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _super_kernel_scope failed."), return false);
    }

    AscendString optionsValue;
    if (matchedNode.GetAttr("_super_kernel_options", optionsValue) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_super_kernel_options", optionsValue) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _super_kernel_options failed."), return false);
    }

    AscendString aicoreNum;
    if (matchedNode.GetAttr("_op_aicore_num", aicoreNum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_aicore_num", aicoreNum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_aicore_num failed."), return false);
    }

    AscendString vectorCoreNum;
    if (matchedNode.GetAttr("_op_vectorcore_num", vectorCoreNum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_vectorcore_num", vectorCoreNum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_vectorcore_num failed."), return false);
    }

    return true;
}

void GetInputsInfo(const std::vector<ge::fusion::SubgraphInput>& subgraphInputs,
                   std::vector<Shape>& inputShapes,
                   std::vector<DataType>& inputDtypes,
                   std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

PatternUniqPtr BuildMatMulPattern(const char* patternName)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);

    auto matMulNode = CompliantNodeBuilder(graph)
        .OpType("MatMul")
        .Name("matmul")
        .IrDefInputs({
            {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .IrDefAttrs({
            {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
            {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
        })
        .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), matMulNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), matMulNode, 1);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulNode, 0));
    auto graphPtr = graphBuilder.BuildAndReset(std::vector<EsTensorHolder>{output});
    auto pattern = std::make_unique<Pattern>(std::move(*graphPtr));
    pattern->CaptureTensor({matMulNode, kCaptureTensorIdx});
    return pattern;
}

PatternUniqPtr BuildMatMulV2Pattern(const char* patternName)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);

    auto matMulV2Node = CompliantNodeBuilder(graph)
        .OpType("MatMulV2")
        .Name("matmul_v2")
        .IrDefInputs({
            {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .IrDefAttrs({
            {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
            {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
        })
        .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), matMulV2Node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), matMulV2Node, 1);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulV2Node, 0));
    auto graphPtr = graphBuilder.BuildAndReset(std::vector<EsTensorHolder>{output});
    auto pattern = std::make_unique<Pattern>(std::move(*graphPtr));
    pattern->CaptureTensor({matMulV2Node, kCaptureTensorIdx});
    return pattern;
}

PatternUniqPtr BuildMatMulV2WithBiasPattern(const char* patternName)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);
    auto bias = graphBuilder.CreateInput(2);

    auto matMulV2Node = CompliantNodeBuilder(graph)
        .OpType("MatMulV2")
        .Name("matmul_v2_bias")
        .IrDefInputs({
            {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
        })
        .IrDefOutputs({
            {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .IrDefAttrs({
            {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
            {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
        })
        .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), matMulV2Node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), matMulV2Node, 1);
    AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), matMulV2Node, 2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulV2Node, 0));
    auto graphPtr = graphBuilder.BuildAndReset(std::vector<EsTensorHolder>{output});
    auto pattern = std::make_unique<Pattern>(std::move(*graphPtr));
    pattern->CaptureTensor({matMulV2Node, kCaptureTensorIdx});
    return pattern;
}

} // namespace

std::vector<PatternUniqPtr> MatMulToMatmulV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;
    patternGraphs.emplace_back(BuildMatMulPattern("pattern_matmul"));
    patternGraphs.emplace_back(BuildMatMulV2Pattern("pattern_matmulv2"));
    patternGraphs.emplace_back(BuildMatMulV2WithBiasPattern("pattern_matmulv2_bias"));
    return patternGraphs;
}

bool MatMulToMatmulV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor."), return false);
    GNode matchedNode = nodeIo.node;

    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
                      OPS_LOG_D(kPassName, "Can't get platformInfo."), return false);

    bool supportL12btBf16 = IsSupportL12BtBf16(platformInfo);
    FUSION_PASS_CHECK(!supportL12btBf16,
                      OPS_LOG_D(kPassName, "This fusion pass is not supported on this platform."),
                      return false);

    FUSION_PASS_CHECK(!CheckInputDtype(matchedNode),
                      OPS_LOG_W(kPassName, "Input data type must be FP16, BF16, FP32 or INT8 when TransferOpTypeV1V2ToV3."),
                      return false);

    return true;
}

std::unique_ptr<Graph> MatMulToMatmulV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor in Replacement."), return nullptr);
    GNode matchedNode = nodeIo.node;

    std::vector<ge::fusion::SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    bool transX1 = false;
    bool transX2 = false;
    FUSION_PASS_CHECK(matchedNode.GetAttr("transpose_x1", transX1) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get transpose_x1 from MatMul failed."), return nullptr);
    FUSION_PASS_CHECK(matchedNode.GetAttr("transpose_x2", transX2) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get transpose_x2 from MatMul failed."), return nullptr);

    int64_t opImplModeEnum = 0x1;
    if (matchedNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) != SUCCESS) {
        OPS_LOG_D(kPassName, "Can't get opImplModeEnum.");
    }

    bool haveBias = matchedNode.GetInputsSize() > kBaseNodeNum;
    int64_t offsetX = 0;

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto rX1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0],
                                                inputShapes[0].GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1],
                                                inputShapes[1].GetDims());

    es::EsTensorHolder rY;
    if (haveBias) {
        auto rBias = replaceGraphBuilder.CreateInput(2, "bias", inputDtypes[2], inputFormats[2],
                                                     inputShapes[2].GetDims());
        rY = es::MatMulV3(rX1, rX2, rBias, nullptr, transX1, transX2, offsetX, opImplModeEnum);
    } else {
        rY = es::MatMulV3(rX1, rX2, nullptr, nullptr, transX1, transX2, offsetX, opImplModeEnum);
    }

    GNode v3Node = *rY.GetProducer();
    TensorDesc inputDesc;
    int32_t inputSize = static_cast<int32_t>(matchedNode.GetInputsSize());
    for (int32_t i = 0; i < inputSize; i++) {
        if (matchedNode.GetInputDesc(i, inputDesc) == GRAPH_SUCCESS) {
            v3Node.UpdateInputDesc(i, inputDesc);
        }
    }

    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matchedNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output tensor desc failed."), return nullptr);
    FUSION_PASS_CHECK(v3Node.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Update output tensor desc failed."), return nullptr);

    FUSION_PASS_CHECK(!CopyOtherAttrs(matchedNode, v3Node),
                      OPS_LOG_E(kPassName, "Copy other attrs failed."), return nullptr);

    std::unique_ptr<Graph> replaceGraph = replaceGraphBuilder.BuildAndReset(std::vector<EsTensorHolder>{rY});
    return std::move(replaceGraph);
}

REG_FUSION_PASS(MatMulToMatmulV3FusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
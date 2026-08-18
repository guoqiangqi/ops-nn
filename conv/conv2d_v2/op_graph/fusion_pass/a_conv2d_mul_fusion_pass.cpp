/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "a_conv2d_mul_fusion_pass.h"

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "graph/graph.h"
#include "register/register_custom_pass.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace AConv2dMulFusion;
using namespace ge;

void AConv2dMulFusionPass::InitMember()
{
    mulNode = nullptr;
    scaleNode = nullptr;
    filterNode = nullptr;
    biasNode = nullptr;
    mulNonConstInputIdx = -1;
    mulConstInputIdx = -1;
}

bool AConv2dMulFusionPass::CheckMatchStructure(const GNode& matchNode)
{
    auto consumers = matchNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& consumer : consumers) {
        if (consumer.first == nullptr) {
            continue;
        }
        AscendString type;
        FUSION_PASS_CHECK_NOLOG(consumer.first->GetType(type) != GRAPH_SUCCESS, continue);
        if (type == MUL) {
            mulNode = consumer.first;
            break;
        }
    }
    FUSION_PASS_CHECK(mulNode == nullptr, OP_LOGD(FUSION_NAME, "conv output has no Mul consumer, no fusion."),
                      return false);

    int32_t connectedInputs = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(mulNode->GetInputsSize()); ++i) {
        if (mulNode->GetInDataNodesAndPortIndexs(i).first != nullptr) {
            connectedInputs++;
        }
    }
    FUSION_PASS_CHECK(connectedInputs != MUL_INPUT_NUMS,
                      OP_LOGD(FUSION_NAME, "mul connected input count %d != 2, no fusion.", connectedInputs),
                      return false);
    return true;
}

bool AConv2dMulFusionPass::DetermineMulInputIndices()
{
    int32_t constCnt = 0;
    int32_t nonConstCnt = 0;
    for (int32_t i = 0; i < MUL_INPUT_NUMS; ++i) {
        auto inPair = mulNode->GetInDataNodesAndPortIndexs(i);
        FUSION_PASS_CHECK(inPair.first == nullptr,
                          OP_LOGD(convDescInfo.nodeNameStr, "mul input %d is null, no fusion.", i),
                          return false);
        AscendString type;
        FUSION_PASS_CHECK(inPair.first->GetType(type) != GRAPH_SUCCESS,
                          OP_LOGD(convDescInfo.nodeNameStr, "cannot get mul input %d type, no fusion.", i),
                          return false);
        if (type == CONST) {
            mulConstInputIdx = i;
            scaleNode = inPair.first;
            constCnt++;
        } else {
            mulNonConstInputIdx = i;
            nonConstCnt++;
        }
    }
    FUSION_PASS_CHECK(constCnt != 1 || nonConstCnt != 1,
                      OP_LOGD(convDescInfo.nodeNameStr, "mul must have 1 const and 1 non-const input, no fusion."),
                      return false);
    return true;
}

bool AConv2dMulFusionPass::CheckWeightConst(const GNode& convNode)
{
    auto filterPair = convNode.GetInDataNodesAndPortIndexs(INPUT_FILTER_INDEX);
    FUSION_PASS_CHECK(filterPair.first == nullptr,
                      OP_LOGD(convDescInfo.nodeNameStr, "filter input is null, no fusion."),
                      return false);
    AscendString filterType;
    FUSION_PASS_CHECK(filterPair.first->GetType(filterType) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "cannot get filter type, no fusion."), return false);
    FUSION_PASS_CHECK(filterType != CONST, OP_LOGD(convDescInfo.nodeNameStr, "filter is not Const, no fusion."),
                      return false);
    filterNode = filterPair.first;

    if (convDescInfo.hasBias) {
        auto biasPair = convNode.GetInDataNodesAndPortIndexs(INPUT_BIAS_INDEX);
        FUSION_PASS_CHECK(biasPair.first == nullptr,
                          OP_LOGD(convDescInfo.nodeNameStr, "bias input is null, no fusion."),
                          return false);
        AscendString biasType;
        FUSION_PASS_CHECK(biasPair.first->GetType(biasType) != GRAPH_SUCCESS,
                          OP_LOGD(convDescInfo.nodeNameStr, "cannot get bias type, no fusion."), return false);
        FUSION_PASS_CHECK(biasType != CONST, OP_LOGD(convDescInfo.nodeNameStr, "bias is not Const, no fusion."),
                          return false);
        biasNode = biasPair.first;
    }
    return true;
}

bool AConv2dMulFusionPass::CheckScaleShape(const GNode& convNode) const
{
    AscendString convType;
    FUSION_PASS_CHECK(convNode.GetType(convType) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "can not get conv type, no fusion."), return false);
    if (convType == CONV2D) {
        return CheckScaleShapeConv2d();
    }
    return CheckScaleShapeConv3d();
}

bool AConv2dMulFusionPass::CheckScaleShapeConv2d() const
{
    const auto& outShape = convDescInfo.outputShape;
    FUSION_PASS_CHECK(static_cast<int32_t>(outShape.size()) != CONV2D_DIM_SIZE,
                      OP_LOGD(convDescInfo.nodeNameStr, "conv output dim %zu != 4, no fusion.", outShape.size()),
                      return false);
    Format outFormat = convDescInfo.outputFormat;
    FUSION_PASS_CHECK(outFormat != FORMAT_NCHW && outFormat != FORMAT_NHWC,
                      OP_LOGD(convDescInfo.nodeNameStr, "conv output format not NCHW/NHWC, no fusion."), return false);
    int64_t outputC = (outFormat == FORMAT_NCHW) ? outShape[NCHW_C_POSITION] : outShape[NHWC_C_POSITION];

    TensorDesc scaleDesc;
    FUSION_PASS_CHECK(scaleNode->GetOutputDesc(OUTPUT_INDEX, scaleDesc) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "can not get scale desc, no fusion."), return false);
    FUSION_PASS_CHECK(ConvFusionUtilsPass::IsUnknownShape(scaleDesc),
                      OP_LOGD(convDescInfo.nodeNameStr, "scale has unknown shape, no fusion."), return false);
    auto scaleDims = scaleDesc.GetShape().GetDims();
    if (scaleDims.empty()) {
        return true;
    }
    FUSION_PASS_CHECK(scaleDims.size() != 1,
                      OP_LOGD(convDescInfo.nodeNameStr, "scale dim %zu != 1, no fusion.", scaleDims.size()),
                      return false);
    FUSION_PASS_CHECK(scaleDims[0] != 1 && scaleDims[0] != outputC,
                      OP_LOGD(convDescInfo.nodeNameStr, "scale shape is not scalar or channel-wise, no fusion."),
                      return false);
    return true;
}

bool AConv2dMulFusionPass::CheckScaleShapeConv3d() const
{
    const auto& outShape = convDescInfo.outputShape;
    FUSION_PASS_CHECK(static_cast<int32_t>(outShape.size()) != CONV3D_DIM_SIZE,
                      OP_LOGD(convDescInfo.nodeNameStr, "conv output dim %zu != 5, no fusion.", outShape.size()),
                      return false);
    int64_t outputC = outShape[NDHWC_C_POSITION];
    if (outputC < 0) {
        OP_LOGD(convDescInfo.nodeNameStr, "conv output channel is %ld, which is unknown shape, no fusion.", outputC);
        return false;
    }
    TensorDesc scaleDesc;
    FUSION_PASS_CHECK(scaleNode->GetOutputDesc(OUTPUT_INDEX, scaleDesc) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "can not get scale desc, no fusion."), return false);
    FUSION_PASS_CHECK(ConvFusionUtilsPass::IsUnknownShape(scaleDesc),
                      OP_LOGD(convDescInfo.nodeNameStr, "scale has unknown shape, no fusion."), return false);
    auto scaleDims = scaleDesc.GetShape().GetDims();

    if (scaleDims.size() == 1) {
        FUSION_PASS_CHECK(scaleDims[0] != outputC,
                          OP_LOGD(convDescInfo.nodeNameStr, "scale 1D C mismatch, no fusion."), return false);
        return true;
    }
    if (scaleDims.size() == static_cast<size_t>(CONV3D_DIM_SIZE)) {
        FUSION_PASS_CHECK(scaleDims[0] != 1 || scaleDims[1] != 1 || scaleDims[2] != 1 || scaleDims[3] != 1 ||
                              scaleDims[4] != outputC,
                          OP_LOGD(convDescInfo.nodeNameStr, "scale 5D not channel-wise, no fusion."), return false);
        return true;
    }
    OP_LOGD(convDescInfo.nodeNameStr, "scale dim %zu not 1 or 5, no fusion.", scaleDims.size());
    return false;
}

bool AConv2dMulFusionPass::MeetRequirements(const GNode& convNode)
{
    OP_LOGD(convDescInfo.nodeNameStr, "Begin to do AConv2dMulFusionPass.");

    auto convConsumers = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(convConsumers.size() != SINGLE_CONSUMER_CNT,
                      OP_LOGD(convDescInfo.nodeNameStr, "conv output consumer count %zu != 1, no fusion.",
                              convConsumers.size()),
                      return false);

    AscendString convType;
    FUSION_PASS_CHECK(convNode.GetType(convType) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "can not get conv type, no fusion."), return false);
    if (convType == CONV3D) {
        auto mulConsumers = mulNode->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
        FUSION_PASS_CHECK(mulConsumers.size() > SINGLE_CONSUMER_CNT,
                          OP_LOGD(convDescInfo.nodeNameStr, "conv3d mul output consumer count %zu > 1, no fusion.",
                                  mulConsumers.size()),
                          return false);
    }

    FUSION_PASS_CHECK_NOLOG(!DetermineMulInputIndices(), return false);
    FUSION_PASS_CHECK_NOLOG(!CheckWeightConst(convNode), return false);
    FUSION_PASS_CHECK_NOLOG(!CheckScaleShape(convNode), return false);
    return true;
}

std::set<AscendString> AConv2dMulFusionPass::GetNodeTypes() const { return {CONV2D, CONV3D}; }

void AConv2dMulFusionPass::PrintGraphStructure() const {}

bool AConv2dMulFusionPass::CreateScaleMulNode(Graph& graph, const AscendString& name, const TensorDesc& dataDesc,
                                               const TensorDesc& outDesc, GNode& scaleMulNode) const
{
    scaleMulNode = es::CompliantNodeBuilder(&graph)
                       .OpType(MUL.GetString())
                       .Name(name.GetString())
                       .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                     {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                       .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                       .Build();
    TensorDesc scaleDesc;
    FUSION_PASS_CHECK_NOLOG(scaleNode->GetOutputDesc(OUTPUT_INDEX, scaleDesc) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(scaleMulNode.UpdateInputDesc(mulNonConstInputIdx, dataDesc) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(scaleMulNode.UpdateInputDesc(mulConstInputIdx, scaleDesc) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(scaleMulNode.UpdateOutputDesc(OUTPUT_INDEX, outDesc) != GRAPH_SUCCESS, return false);
    return true;
}

bool AConv2dMulFusionPass::RelinkConvOutputToMulConsumers(Graph& graph, GNode& convNode)
{
    auto consumers = mulNode->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& [consumer, inPort] : consumers) {
        FUSION_PASS_CHECK(consumer == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "mul's consumer is null."),
                          return false);
        FUSION_PASS_CHECK(graph.RemoveEdge(*mulNode, OUTPUT_INDEX, *consumer, inPort) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "remove edge between mul and mul's consumer failed."),
                          return false);
        FUSION_PASS_CHECK(graph.AddDataEdge(convNode, OUTPUT_INDEX, *consumer, inPort) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "add edge between conv and mul's consumer failed."),
                          return false);
    }
    return true;
}

bool AConv2dMulFusionPass::InsertFilterMul(Graph& graph, GNode& convNode)
{
    TensorDesc filterDataDesc;
    FUSION_PASS_CHECK_NOLOG(filterNode->GetOutputDesc(OUTPUT_INDEX, filterDataDesc) != GRAPH_SUCCESS, return false);

    AscendString mulName;
    FUSION_PASS_CHECK_NOLOG(mulNode->GetName(mulName) != GRAPH_SUCCESS, return false);
    std::string filterMulName = std::string(mulName.GetString()) + FILTER_MUL_NAME_SUFFIX;
    GNode filterMulNode;
    FUSION_PASS_CHECK_NOLOG(!CreateScaleMulNode(graph, AscendString(filterMulName.c_str()),
                                                 filterDataDesc, convDescInfo.filterDesc, filterMulNode),
                             return false);

    FUSION_PASS_CHECK(graph.RemoveEdge(*filterNode, OUTPUT_INDEX, convNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "remove edge between filter and conv failed."), return false);
    FUSION_PASS_CHECK(graph.AddDataEdge(*filterNode, OUTPUT_INDEX, filterMulNode, mulNonConstInputIdx) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "add edge between filter and filterMul failed."), return false);
    FUSION_PASS_CHECK(graph.AddDataEdge(*scaleNode, OUTPUT_INDEX, filterMulNode, mulConstInputIdx) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "add edge between scale and filterMul failed."), return false);
    FUSION_PASS_CHECK(graph.AddDataEdge(filterMulNode, OUTPUT_INDEX, convNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "add edge between filterMul and conv failed."), return false);
    return true;
}

bool AConv2dMulFusionPass::InsertBiasMul(Graph& graph, GNode& convNode)
{
    TensorDesc biasDataDesc;
    FUSION_PASS_CHECK_NOLOG(biasNode->GetOutputDesc(OUTPUT_INDEX, biasDataDesc) != GRAPH_SUCCESS, return false);

    AscendString mulName;
    FUSION_PASS_CHECK_NOLOG(mulNode->GetName(mulName) != GRAPH_SUCCESS, return false);
    std::string biasMulName = std::string(mulName.GetString()) + BIAS_MUL_NAME_SUFFIX;
    GNode biasMulNode;
    FUSION_PASS_CHECK_NOLOG(!CreateScaleMulNode(graph, AscendString(biasMulName.c_str()),
                                                 biasDataDesc, convDescInfo.biasDesc, biasMulNode),
                             return false);

    FUSION_PASS_CHECK(graph.RemoveEdge(*biasNode, OUTPUT_INDEX, convNode, INPUT_BIAS_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "remove edge between bias and conv failed."), return false);
    FUSION_PASS_CHECK(graph.AddDataEdge(*biasNode, OUTPUT_INDEX, biasMulNode, mulNonConstInputIdx) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "add edge between bias and biasMul failed."), return false);
    FUSION_PASS_CHECK(graph.AddDataEdge(*scaleNode, OUTPUT_INDEX, biasMulNode, mulConstInputIdx) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "add edge between scale and biasMul failed."), return false);
    FUSION_PASS_CHECK(graph.AddDataEdge(biasMulNode, OUTPUT_INDEX, convNode, INPUT_BIAS_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "add edge between biasMul and conv failed."), return false);
    return true;
}

bool AConv2dMulFusionPass::ConvFusionReplaceImpl(GraphPtr& graph, GNode& convNode, CustomPassContext& passContext)
{
    FUSION_PASS_CHECK(!RelinkConvOutputToMulConsumers(*graph, convNode),
                      OP_LOGE(convDescInfo.nodeNameStr, "relink conv output to mul's consumers failed."), return false);
    FUSION_PASS_CHECK(!InsertFilterMul(*graph, convNode),
                      OP_LOGE(convDescInfo.nodeNameStr, "insert filterMul failed."), return false);
    if (convDescInfo.hasBias) {
        FUSION_PASS_CHECK(!InsertBiasMul(*graph, convNode),
                          OP_LOGE(convDescInfo.nodeNameStr, "insert biasMul failed."), return false);
    }
    FUSION_PASS_CHECK(graph->RemoveNode(*mulNode) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "remove original mul node failed."), return false);
    return true;
}

REG_FUSION_PASS(AConv2dMulFusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace Ops

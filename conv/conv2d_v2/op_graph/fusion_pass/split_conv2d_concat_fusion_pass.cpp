/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use it in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "split_conv2d_concat_fusion_pass.h"

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "graph/utils/type_utils.h"
#include "register/register_custom_pass.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace SplitConv2dConcatFusion;
using namespace ge;
using namespace fusion;

void SplitConv2dConcatFusionPass::InitMember()
{
    splitNode_ = nullptr;
    concatNode_ = nullptr;
    convNodes_.clear();
    groups_ = 0;
    splitAxis_ = 0;
    isSplitV_ = false;
    isConcatV2_ = false;
    hasBias_ = false;
    weightAxisPos_ = 0;
    fmapDesc_ = TensorDesc();
    outputDesc_ = TensorDesc();
}

int32_t SplitConv2dConcatFusionPass::GetSplitDataInputIdx() const
{
    return isSplitV_ ? SPLITV_DATA_INPUT_IDX : SPLIT_DATA_INPUT_IDX;
}

int32_t SplitConv2dConcatFusionPass::GetSplitDimInputIdx() const
{
    return isSplitV_ ? SPLITV_DIM_INPUT_IDX : SPLIT_DIM_INPUT_IDX;
}

int32_t SplitConv2dConcatFusionPass::GetConcatDimInputIdx() const
{
    return isConcatV2_ ? static_cast<int32_t>(convNodes_.size()) : 0;
}

int32_t SplitConv2dConcatFusionPass::GetWeightAxisPos(Format weightFormat) const
{
    if (weightFormat == FORMAT_HWCN) {
        return FORMAT_HWCN_N_POS;
    }
    return FORMAT_NCHW_N_POS;
}

bool SplitConv2dConcatFusionPass::GetAxisValue(const GNode& constNode, int32_t& axisVal) const
{
    Tensor axisTensor;
    FUSION_PASS_CHECK(constNode.GetAttr(AscendString("value"), axisTensor) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get const value attr failed."), return false);
    auto dataPtr = axisTensor.GetData();
    FUSION_PASS_CHECK(dataPtr == nullptr, OP_LOGW(FUSION_NAME, "axis tensor data is null."), return false);
    axisVal = *reinterpret_cast<const int32_t*>(dataPtr);
    return true;
}

bool SplitConv2dConcatFusionPass::AnalyzeMidLayer(const GNode& splitNode)
{
    auto splitOutputs = splitNode.GetOutputsSize();
    FUSION_PASS_CHECK(splitOutputs < 2, OP_LOGW(FUSION_NAME, "split output count less than 2."), return false);

    size_t baseInputCnt = 0;
    std::vector<int64_t> baseWeightShape;
    Format baseWeightFormat = FORMAT_RESERVED;
    for (size_t i = 0; i < splitOutputs; ++i) {
        auto consumers = splitNode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
        FUSION_PASS_CHECK(consumers.empty(), OP_LOGW(FUSION_NAME, "split output %zu has no consumer.", i),
                          return false);
        FUSION_PASS_CHECK(consumers.size() != 1, OP_LOGW(FUSION_NAME, "split output %zu has multi consumers.", i),
                          return false);
        GNode convNode = *consumers[0].first;
        AscendString convType;
        FUSION_PASS_CHECK(convNode.GetType(convType) != GRAPH_SUCCESS, OP_LOGW(FUSION_NAME, "get conv type failed."),
                          return false);
        FUSION_PASS_CHECK(convType != CONV2D_TYPE, OP_LOGW(FUSION_NAME, "split output %zu is not Conv2D.", i),
                          return false);
        convNodes_.push_back(convNode);

        size_t connectedInputs = 1;
        for (size_t j = 1; j < convNode.GetInputsSize(); ++j) {
            auto inPair = convNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(j));
            if (inPair.first != nullptr) {
                connectedInputs++;
            }
        }
        FUSION_PASS_CHECK(connectedInputs < 2, OP_LOGW(FUSION_NAME, "conv2d connected inputs less than 2."),
                          return false);
        if (i == 0) {
            baseInputCnt = connectedInputs;
            hasBias_ = connectedInputs > 2;
            TensorDesc weightDesc;
            FUSION_PASS_CHECK(convNode.GetInputDesc(INPUT_FILTER_INDEX, weightDesc) != GRAPH_SUCCESS,
                              OP_LOGW(FUSION_NAME, "get weight desc failed."), return false);
            baseWeightShape = weightDesc.GetOriginShape().GetDims();
            baseWeightFormat = weightDesc.GetOriginFormat();
            FUSION_PASS_CHECK(baseWeightFormat != FORMAT_HWCN && baseWeightFormat != FORMAT_NCHW,
                              OP_LOGW(FUSION_NAME, "weight format only support HWCN or NCHW."), return false);
            FUSION_PASS_CHECK(ConvFusionUtilsPass::IsUnknownShape(weightDesc),
                              OP_LOGW(FUSION_NAME, "unknown shape not supported."), return false);
        }
        FUSION_PASS_CHECK(connectedInputs != baseInputCnt, OP_LOGW(FUSION_NAME, "conv2d input count inconsistent."),
                          return false);

        auto convOutputs = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
        FUSION_PASS_CHECK(convOutputs.size() != 1, OP_LOGW(FUSION_NAME, "conv2d output is multi-refer."), return false);
        AscendString outType;
        FUSION_PASS_CHECK(convOutputs[0].first->GetType(outType) != GRAPH_SUCCESS,
                          OP_LOGW(FUSION_NAME, "get conv output type failed."), return false);
        FUSION_PASS_CHECK(outType != CONCAT && outType != CONCAT_V2,
                          OP_LOGW(FUSION_NAME, "conv output is not Concat/ConcatV2."), return false);
        if (concatNode_ == nullptr) {
            concatNode_ = convOutputs[0].first;
            isConcatV2_ = (outType == CONCAT_V2);
        } else {
            AscendString existingName;
            AscendString curName;
            concatNode_->GetName(existingName);
            convOutputs[0].first->GetName(curName);
            FUSION_PASS_CHECK(curName != existingName, OP_LOGW(FUSION_NAME, "conv outputs go to different concat."),
                              return false);
        }

        for (size_t j = 1; j < convNode.GetInputsSize(); ++j) {
            auto inputPair = convNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(j));
            if (inputPair.first == nullptr) {
                continue;
            }
            AscendString inType;
            FUSION_PASS_CHECK(inputPair.first->GetType(inType) != GRAPH_SUCCESS,
                              OP_LOGW(FUSION_NAME, "get conv input type failed."), return false);
            FUSION_PASS_CHECK(NEW_CCAT_IN.find(inType) == NEW_CCAT_IN.end(),
                              OP_LOGW(FUSION_NAME, "conv input %zu is not const type.", j), return false);
        }
    }
    return true;
}

bool SplitConv2dConcatFusionPass::VerifySptCcatAxis(const GNode& splitNode)
{
    auto splitInputs = splitNode.GetInDataNodesAndPortIndexs(GetSplitDimInputIdx());
    FUSION_PASS_CHECK(splitInputs.first == nullptr, OP_LOGW(FUSION_NAME, "split dim input is null."), return false);
    AscendString splitDimType;
    FUSION_PASS_CHECK(splitInputs.first->GetType(splitDimType) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get split dim type failed."), return false);
    FUSION_PASS_CHECK(splitDimType != CONST, OP_LOGW(FUSION_NAME, "split dim is not Const."), return false);

    int32_t splitAxis = 0;
    FUSION_PASS_CHECK(!GetAxisValue(*splitInputs.first, splitAxis), OP_LOGW(FUSION_NAME, "get split axis failed."),
                      return false);

    auto concatInputs = concatNode_->GetInDataNodesAndPortIndexs(GetConcatDimInputIdx());
    FUSION_PASS_CHECK(concatInputs.first == nullptr, OP_LOGW(FUSION_NAME, "concat dim input is null."), return false);
    AscendString concatDimType;
    FUSION_PASS_CHECK(concatInputs.first->GetType(concatDimType) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get concat dim type failed."), return false);
    FUSION_PASS_CHECK(concatDimType != CONST, OP_LOGW(FUSION_NAME, "concat dim is not Const."), return false);

    int32_t concatAxis = 0;
    FUSION_PASS_CHECK(!GetAxisValue(*concatInputs.first, concatAxis), OP_LOGW(FUSION_NAME, "get concat axis failed."),
                      return false);
    FUSION_PASS_CHECK(concatAxis != splitAxis, OP_LOGW(FUSION_NAME, "split axis != concat axis."), return false);

    TensorDesc fmapDesc;
    FUSION_PASS_CHECK(convNodes_[0].GetInputDesc(INPUT_FMAP_INDEX, fmapDesc) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get fmap desc failed."), return false);
    std::string fmtStr = TypeUtils::FormatToAscendString(fmapDesc.GetOriginFormat()).GetString();
    size_t cPos = fmtStr.find('C');
    FUSION_PASS_CHECK(cPos == std::string::npos, OP_LOGW(FUSION_NAME, "format has no C dim."), return false);
    int32_t axisPos = static_cast<int32_t>(cPos);
    if (concatAxis == -1) {
        FUSION_PASS_CHECK(axisPos != NHWC_C_POSITION, OP_LOGW(FUSION_NAME, "axis=-1 only for NHWC."), return false);
        splitAxis_ = NHWC_C_POSITION;
        return true;
    }
    FUSION_PASS_CHECK(concatAxis != axisPos, OP_LOGW(FUSION_NAME, "axis not on C dim."), return false);
    splitAxis_ = axisPos;
    return true;
}

bool SplitConv2dConcatFusionPass::MeetRequirements(const GNode& splitNode)
{
    AscendString splitType;
    FUSION_PASS_CHECK(splitNode.GetType(splitType) != GRAPH_SUCCESS, OP_LOGW(FUSION_NAME, "get split type failed."),
                      return false);
    isSplitV_ = (splitType == SPLIT_V);
    splitNode_ = std::make_shared<GNode>(splitNode);

    FUSION_PASS_CHECK(!AnalyzeMidLayer(splitNode), OP_LOGD(FUSION_NAME, "analyze mid layer failed."), return false);

    auto concatInputs = concatNode_->GetInputsSize();
    FUSION_PASS_CHECK(concatInputs != convNodes_.size() + 1, OP_LOGW(FUSION_NAME, "concat input count mismatch."),
                      return false);

    FUSION_PASS_CHECK(!VerifySptCcatAxis(splitNode), OP_LOGD(FUSION_NAME, "verify axis failed."), return false);

    ConvDescInfo convDescInfo;
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::GetConvDescInfo(convNodes_[0], convDescInfo),
                      OP_LOGW(FUSION_NAME, "get conv desc info failed."), return false);

    for (size_t n = 1; n < convNodes_[0].GetInputsSize(); ++n) {
        auto inPair = convNodes_[0].GetInDataNodesAndPortIndexs(static_cast<int32_t>(n));
        if (inPair.first == nullptr) {
            continue;
        }
        TensorDesc bDesc;
        FUSION_PASS_CHECK(convNodes_[0].GetInputDesc(static_cast<int32_t>(n), bDesc) != GRAPH_SUCCESS,
                          OP_LOGW(FUSION_NAME, "get conv input %zu desc failed.", n), return false);
        FUSION_PASS_CHECK(DATA_TYPE_IN.find(bDesc.GetDataType()) == DATA_TYPE_IN.end(),
                          OP_LOGW(FUSION_NAME, "conv input %zu dtype not supported.", n), return false);
    }

    TensorDesc weightDesc;
    FUSION_PASS_CHECK(convNodes_[0].GetInputDesc(INPUT_FILTER_INDEX, weightDesc) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get weight desc failed."), return false);
    weightAxisPos_ = GetWeightAxisPos(weightDesc.GetOriginFormat());

    auto splitDataPair = splitNode.GetInDataNodesAndPortIndexs(GetSplitDataInputIdx());
    FUSION_PASS_CHECK(splitDataPair.first == nullptr, OP_LOGW(FUSION_NAME, "split data input is null."), return false);
    FUSION_PASS_CHECK(splitNode.GetInputDesc(GetSplitDataInputIdx(), fmapDesc_) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get split data desc failed."), return false);

    FUSION_PASS_CHECK(concatNode_->GetOutputDesc(OUTPUT_INDEX, outputDesc_) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get concat output desc failed."), return false);

    groups_ = static_cast<int64_t>(convNodes_.size());
    return true;
}

std::set<AscendString> SplitConv2dConcatFusionPass::GetNodeTypes() const { return {SPLIT, SPLIT_V}; }

Status SplitConv2dConcatFusionPass::ConvFusionPreImpl(GraphPtr& graph, GNode& splitNode, const CustomPassContext&)
{
    auto dimPair = splitNode.GetInDataNodesAndPortIndexs(GetSplitDimInputIdx());
    if (dimPair.first != nullptr) {
        GNode dimNode = *dimPair.first;
        FUSION_PASS_CHECK(graph->RemoveNode(dimNode) != GRAPH_SUCCESS,
                          OP_LOGE(FUSION_NAME, "remove split dim node failed."), return FAILED);
    }
    if (isSplitV_) {
        auto sizePair = splitNode.GetInDataNodesAndPortIndexs(SPLITV_SIZE_SPLITS_INPUT_IDX);
        if (sizePair.first != nullptr) {
            GNode sizeNode = *sizePair.first;
            FUSION_PASS_CHECK(graph->RemoveNode(sizeNode) != GRAPH_SUCCESS,
                              OP_LOGE(FUSION_NAME, "remove size_splits node failed."), return FAILED);
        }
    }
    auto concatDimPair = concatNode_->GetInDataNodesAndPortIndexs(GetConcatDimInputIdx());
    if (concatDimPair.first != nullptr) {
        GNode concatDimNode = *concatDimPair.first;
        FUSION_PASS_CHECK(graph->RemoveNode(concatDimNode) != GRAPH_SUCCESS,
                          OP_LOGE(FUSION_NAME, "remove concat dim node failed."), return FAILED);
    }
    return SUCCESS;
}

bool SplitConv2dConcatFusionPass::ConvFusionReplaceImpl(GraphPtr&, const GNode& splitNode,
                                                        CustomPassContext& passContext)
{
    return DefaultConvFusionReplaceImpl(splitNode, passContext);
}

std::unique_ptr<SubgraphBoundary> SplitConv2dConcatFusionPass::ConstructBoundary(const GNode&)
{
    auto boundary = std::make_unique<SubgraphBoundary>();

    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphInput(boundary, *splitNode_, GetSplitDataInputIdx(), 0),
                            return nullptr);

    for (size_t i = 0; i < convNodes_.size(); ++i) {
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphInput(boundary, convNodes_[i], INPUT_FILTER_INDEX,
                                                                       static_cast<int64_t>(i + 1)),
                                return nullptr);
    }
    if (hasBias_) {
        for (size_t i = 0; i < convNodes_.size(); ++i) {
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, convNodes_[i], INPUT_BIAS_INDEX,
                                                       static_cast<int64_t>(convNodes_.size() + 1 + i)),
                return nullptr);
        }
    }

    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphOutput(boundary, *concatNode_, OUTPUT_INDEX, 0),
                            return nullptr);
    return boundary;
}

GraphUniqPtr SplitConv2dConcatFusionPass::Replacement(const GNode&)
{
    auto graphBuilder = es::EsGraphBuilder("replacement");
    auto fmap = graphBuilder.CreateInput(static_cast<int64_t>(0));

    std::vector<es::EsTensorHolder> filters;
    for (size_t i = 0; i < convNodes_.size(); ++i) {
        filters.push_back(graphBuilder.CreateInput(static_cast<int64_t>(i + 1)));
    }
    std::vector<es::EsTensorHolder> biases;
    if (hasBias_) {
        for (size_t i = 0; i < convNodes_.size(); ++i) {
            biases.push_back(graphBuilder.CreateInput(static_cast<int64_t>(convNodes_.size() + 1 + i)));
        }
    }

    Graph* geGraph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto weightAxis = graphBuilder.CreateScalar(weightAxisPos_);
    std::vector<ge::es::CompliantNodeBuilder::IrInputDef> wConcatInputs = {
        {"concat_dim", es::CompliantNodeBuilder::kEsIrInputRequired, ""}};
    for (size_t i = 0; i < convNodes_.size(); ++i) {
        wConcatInputs.push_back({"x", es::CompliantNodeBuilder::kEsIrInputDynamic, ""});
    }
    GNode filterConcatNode = es::CompliantNodeBuilder(geGraph)
                                 .OpType("Concat")
                                 .Name("weight_concat")
                                 .IrDefInputs(wConcatInputs)
                                 .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                 .InstanceDynamicInputNum("x", static_cast<int32_t>(convNodes_.size()))
                                 .Build();
    int64_t nAttr = static_cast<int64_t>(convNodes_.size());
    filterConcatNode.SetAttr(AscendString("N"), nAttr);
    geGraph->AddDataEdge(*weightAxis.GetProducer(), weightAxis.GetProducerOutIndex(), filterConcatNode, 0);
    for (size_t i = 0; i < filters.size(); ++i) {
        geGraph->AddDataEdge(*filters[i].GetProducer(), filters[i].GetProducerOutIndex(), filterConcatNode,
                             static_cast<int32_t>(i + 1));
    }

    GNode biasConcatNode;
    if (hasBias_) {
        auto biasAxis = graphBuilder.CreateScalar(BIAS_AXIS);
        std::vector<ge::es::CompliantNodeBuilder::IrInputDef> bConcatInputs = {
            {"concat_dim", es::CompliantNodeBuilder::kEsIrInputRequired, ""}};
        for (size_t i = 0; i < convNodes_.size(); ++i) {
            bConcatInputs.push_back({"x", es::CompliantNodeBuilder::kEsIrInputDynamic, ""});
        }
        biasConcatNode = es::CompliantNodeBuilder(geGraph)
                             .OpType("Concat")
                             .Name("bias_concat")
                             .IrDefInputs(bConcatInputs)
                             .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .InstanceDynamicInputNum("x", static_cast<int32_t>(convNodes_.size()))
                             .Build();
        biasConcatNode.SetAttr(AscendString("N"), nAttr);
        geGraph->AddDataEdge(*biasAxis.GetProducer(), biasAxis.GetProducerOutIndex(), biasConcatNode, 0);
        for (size_t i = 0; i < biases.size(); ++i) {
            geGraph->AddDataEdge(*biases[i].GetProducer(), biases[i].GetProducerOutIndex(), biasConcatNode,
                                 static_cast<int32_t>(i + 1));
        }
    }

    GNode groupConv = es::CompliantNodeBuilder(geGraph)
                          .OpType(CONV2D_TYPE.GetString())
                          .Name("group_conv2d")
                          .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                        {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                        {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                          .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                          .Build();

    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvBaseAttr(convNodes_[0], baseAttrs, convDescInfo),
                            return nullptr);
    groupConv.SetAttr(STRIDES, baseAttrs.strides);
    groupConv.SetAttr(PADS, baseAttrs.pads);
    groupConv.SetAttr(DILATIONS, baseAttrs.dilations);
    groupConv.SetAttr(GROUPS, groups_);
    groupConv.SetAttr(DATA_FORMAT, baseAttrs.dataFormat);
    groupConv.SetAttr(OFFSET_X, baseAttrs.offsetX);

    geGraph->AddDataEdge(*fmap.GetProducer(), fmap.GetProducerOutIndex(), groupConv, INPUT_FMAP_INDEX);
    geGraph->AddDataEdge(filterConcatNode, 0, groupConv, INPUT_FILTER_INDEX);
    if (hasBias_) {
        geGraph->AddDataEdge(biasConcatNode, 0, groupConv, INPUT_BIAS_INDEX);
    }

    groupConv.UpdateInputDesc(INPUT_FMAP_INDEX, fmapDesc_);
    groupConv.UpdateOutputDesc(OUTPUT_INDEX, outputDesc_);

    auto convOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(groupConv, 0));
    std::vector<es::EsTensorHolder> outputs = {convOutput};
    return graphBuilder.BuildAndReset(outputs);
}

void SplitConv2dConcatFusionPass::PrintGraphStructure() const
{
    AscendString nodeName;
    if (splitNode_ != nullptr) {
        splitNode_->GetName(nodeName);
    }
    OP_LOGI(FUSION_NAME, "split_conv2d_concat fusion success: split=%s, groups=%lld.", nodeName.GetString(), groups_);
}

} // namespace Ops

using namespace Ops;
using namespace Ops::NN::Conv;
using namespace ge;
REG_FUSION_PASS(SplitConv2dConcatFusionPass).Stage(ge::CustomPassStage::kCompatibleInherited);

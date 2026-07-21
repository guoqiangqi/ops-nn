/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "split_conv2d_concat_fusion_pass.h"

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "graph/utils/type_utils.h"
#include "register/register_custom_pass.h"
#include "version/ge-compiler_version.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace SplitConv2dConcatFusion;
using namespace ge;
using namespace fusion;

void SplitConv2dConcatFusionPass::InitMember()
{
    concatNode_ = nullptr;
    convNodes_.clear();
    groups_ = 0;
    isSplitV_ = false;
    isConcatV2_ = false;
    hasBias_ = false;
    weightAxisPos_ = 0;
    splitNodeName_ = "";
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
    return isConcatV2_ ? static_cast<int32_t>(convNodes_.size()) : CONCAT_DIM_INPUT_IDX;
}

int32_t SplitConv2dConcatFusionPass::GetFormatAxisPos(Format format, char axisChar) const
{
    std::string fmtStr = TypeUtils::FormatToAscendString(format).GetString();
    size_t found = fmtStr.find(axisChar);
    return found == std::string::npos ? 0 : static_cast<int32_t>(found);
}

bool SplitConv2dConcatFusionPass::GetAxisValue(const GNode& ownerNode, int32_t inputIdx, int32_t& axisVal) const
{
    Tensor axisTensor;
    if (ownerNode.GetInputConstData(inputIdx, axisTensor) == GRAPH_SUCCESS && axisTensor.GetData() != nullptr) {
        axisVal = *reinterpret_cast<const int32_t*>(axisTensor.GetData());
        return true;
    }
    auto inPair = ownerNode.GetInDataNodesAndPortIndexs(inputIdx);
    FUSION_PASS_CHECK(inPair.first == nullptr, OP_LOGW(splitNodeName_.GetString(), "axis input node is null."),
                      return false);
    FUSION_PASS_CHECK(inPair.first->GetAttr(AscendString("value"), axisTensor) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get const value attr failed."), return false);
    auto dataPtr = axisTensor.GetData();
    FUSION_PASS_CHECK(dataPtr == nullptr, OP_LOGW(splitNodeName_.GetString(), "axis tensor data is null."),
                      return false);
    axisVal = *reinterpret_cast<const int32_t*>(dataPtr);
    return true;
}

bool SplitConv2dConcatFusionPass::ExpandNDimInDesc(TensorDesc& desc) const
{
    std::vector<int64_t> shape = desc.GetOriginShape().GetDims();
    if (shape.empty()) {
        shape = desc.GetShape().GetDims();
    }
    FUSION_PASS_CHECK(shape.empty(), OP_LOGW(splitNodeName_.GetString(), "desc shape is empty."), return false);
    size_t pos = 0;
    if (shape.size() == CONCAT_SHAPE_SIZE) {
        pos = static_cast<size_t>(GetFormatAxisPos(desc.GetOriginFormat(), 'N'));
    }
    FUSION_PASS_CHECK(pos >= shape.size(), OP_LOGW(splitNodeName_.GetString(), "N axis pos out of range."),
                      return false);
    shape[pos] *= groups_;
    desc.SetShape(Shape(shape));
    desc.SetOriginShape(Shape(shape));
    return true;
}

size_t SplitConv2dConcatFusionPass::CountConnectedInputs(const GNode& convNode) const
{
    size_t connectedInputs = FMAP_CONNECTED_BASE_CNT;
    for (size_t j = static_cast<size_t>(INPUT_FILTER_INDEX); j < convNode.GetInputsSize(); ++j) {
        auto inPair = convNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(j));
        if (inPair.first != nullptr) {
            connectedInputs++;
        }
    }
    return connectedInputs;
}

bool SplitConv2dConcatFusionPass::CheckConvWeight(const GNode& convNode, std::vector<int64_t>& baseWeightShape,
                                                  Format& baseWeightFormat, bool isFirst)
{
    TensorDesc weightDesc;
    FUSION_PASS_CHECK(convNode.GetInputDesc(INPUT_FILTER_INDEX, weightDesc) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get weight desc failed."), return false);
    FUSION_PASS_CHECK(ConvFusionUtilsPass::IsUnknownShape(weightDesc),
                      OP_LOGW(splitNodeName_.GetString(), "unknown shape not supported."), return false);
    std::vector<int64_t> weightShape = weightDesc.GetOriginShape().GetDims();
    if (weightShape.empty()) {
        weightShape = weightDesc.GetShape().GetDims();
    }
    FUSION_PASS_CHECK(weightShape.empty(), OP_LOGW(splitNodeName_.GetString(), "weight shape is empty."), return false);
    Format weightFormat = weightDesc.GetOriginFormat();
    if (weightFormat == FORMAT_RESERVED || weightFormat == FORMAT_NULL) {
        weightFormat = weightDesc.GetFormat();
    }

    if (isFirst) {
        baseWeightShape = weightShape;
        baseWeightFormat = weightFormat;
        FUSION_PASS_CHECK(baseWeightFormat != FORMAT_HWCN && baseWeightFormat != FORMAT_NCHW,
                          OP_LOGW(splitNodeName_.GetString(), "weight format only support HWCN or NCHW."),
                          return false);
        return true;
    }
    FUSION_PASS_CHECK(weightShape != baseWeightShape, OP_LOGW(splitNodeName_.GetString(), "weight shape inconsistent."),
                      return false);
    FUSION_PASS_CHECK(weightFormat != baseWeightFormat,
                      OP_LOGW(splitNodeName_.GetString(), "weight format inconsistent."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::CheckConvOutputToConcat(const GNode& convNode)
{
    auto convOutputs = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(convOutputs.size() != SINGLE_REF_CNT,
                      OP_LOGW(splitNodeName_.GetString(), "conv2d output is multi-refer."), return false);
    AscendString outType;
    FUSION_PASS_CHECK(convOutputs[FIRST_BRANCH_IDX].first->GetType(outType) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get conv output type failed."), return false);
    FUSION_PASS_CHECK(outType != CONCAT && outType != CONCAT_V2,
                      OP_LOGW(splitNodeName_.GetString(), "conv output is not Concat/ConcatV2."), return false);
    if (concatNode_ == nullptr) {
        concatNode_ = convOutputs[FIRST_BRANCH_IDX].first;
        isConcatV2_ = (outType == CONCAT_V2);
        return true;
    }
    AscendString existingName;
    AscendString curName;
    FUSION_PASS_CHECK(concatNode_->GetName(existingName) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get existing concat name failed."), return false);
    FUSION_PASS_CHECK(convOutputs[FIRST_BRANCH_IDX].first->GetName(curName) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get current concat name failed."), return false);
    FUSION_PASS_CHECK(curName != existingName,
                      OP_LOGW(splitNodeName_.GetString(), "conv outputs go to different concat."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::CheckConvConstInputs(const GNode& convNode) const
{
    for (size_t j = static_cast<size_t>(INPUT_FILTER_INDEX); j < convNode.GetInputsSize(); ++j) {
        auto inputPair = convNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(j));
        if (inputPair.first == nullptr) {
            continue;
        }
        AscendString inType;
        FUSION_PASS_CHECK(inputPair.first->GetType(inType) != GRAPH_SUCCESS,
                          OP_LOGW(splitNodeName_.GetString(), "get conv input type failed."), return false);
        FUSION_PASS_CHECK(NEW_CCAT_IN.find(inType) == NEW_CCAT_IN.end(),
                          OP_LOGW(splitNodeName_.GetString(), "conv input %zu is not const type.", j), return false);
    }
    return true;
}

bool SplitConv2dConcatFusionPass::CheckOneConvBranch(const GNode& convNode, size_t& baseInputCnt,
                                                     std::vector<int64_t>& baseWeightShape, Format& baseWeightFormat,
                                                     bool isFirst)
{
    size_t connectedInputs = CountConnectedInputs(convNode);
    FUSION_PASS_CHECK(connectedInputs < REQUIRED_INPUT_NUMS,
                      OP_LOGW(splitNodeName_.GetString(), "conv2d connected inputs less than 2."), return false);
    if (isFirst) {
        baseInputCnt = connectedInputs;
        hasBias_ = connectedInputs >= CONV_COUNT_PARAMS_BIAS;
    } else {
        FUSION_PASS_CHECK(connectedInputs != baseInputCnt,
                          OP_LOGW(splitNodeName_.GetString(), "conv2d input count inconsistent."), return false);
    }
    FUSION_PASS_CHECK_NOLOG(!CheckConvWeight(convNode, baseWeightShape, baseWeightFormat, isFirst), return false);
    FUSION_PASS_CHECK_NOLOG(!CheckConvOutputToConcat(convNode), return false);
    FUSION_PASS_CHECK_NOLOG(!CheckConvConstInputs(convNode), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::AnalyzeMidLayer(const GNode& splitNode)
{
    auto splitOutputs = splitNode.GetOutputsSize();
    FUSION_PASS_CHECK(splitOutputs < MIN_SPLIT_BRANCH_CNT,
                      OP_LOGW(splitNodeName_.GetString(), "split output count less than 2."), return false);

    size_t baseInputCnt = 0;
    std::vector<int64_t> baseWeightShape;
    Format baseWeightFormat = FORMAT_RESERVED;
    for (size_t i = 0; i < splitOutputs; ++i) {
        auto consumers = splitNode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
        FUSION_PASS_CHECK(consumers.empty(),
                          OP_LOGW(splitNodeName_.GetString(), "split output %zu has no consumer.", i), return false);
        FUSION_PASS_CHECK(consumers.size() != SINGLE_REF_CNT,
                          OP_LOGW(splitNodeName_.GetString(), "split output %zu has multi consumers.", i),
                          return false);
        GNode convNode = *consumers[FIRST_BRANCH_IDX].first;
        AscendString convType;
        FUSION_PASS_CHECK(convNode.GetType(convType) != GRAPH_SUCCESS,
                          OP_LOGW(splitNodeName_.GetString(), "get conv type failed."), return false);
        FUSION_PASS_CHECK(convType != CONV2D, OP_LOGW(splitNodeName_.GetString(), "split output %zu is not Conv2D.", i),
                          return false);
        FUSION_PASS_CHECK(
            !CheckOneConvBranch(convNode, baseInputCnt, baseWeightShape, baseWeightFormat, i == FIRST_BRANCH_IDX),
            OP_LOGD(splitNodeName_.GetString(), "check conv branch %zu failed.", i), return false);
        convNodes_.push_back(convNode);
    }
    return true;
}

bool SplitConv2dConcatFusionPass::CheckConcatDataInputs() const
{
    size_t convCnt = 0;
    for (size_t i = 0; i < concatNode_->GetInputsSize(); ++i) {
        if (static_cast<int32_t>(i) == GetConcatDimInputIdx()) {
            continue;
        }
        auto inPair = concatNode_->GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
        FUSION_PASS_CHECK(inPair.first == nullptr,
                          OP_LOGW(splitNodeName_.GetString(), "concat data input %zu is null.", i), return false);
        AscendString inType;
        FUSION_PASS_CHECK(inPair.first->GetType(inType) != GRAPH_SUCCESS,
                          OP_LOGW(splitNodeName_.GetString(), "get concat input type failed."), return false);
        if (inType == CONV2D) {
            convCnt++;
        }
    }
    FUSION_PASS_CHECK(convCnt != convNodes_.size(),
                      OP_LOGW(splitNodeName_.GetString(), "concat conv input count mismatch."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::VerifySptCcatAxis(const GNode& splitNode)
{
    auto splitDimPair = splitNode.GetInDataNodesAndPortIndexs(GetSplitDimInputIdx());
    FUSION_PASS_CHECK(splitDimPair.first == nullptr, OP_LOGW(splitNodeName_.GetString(), "split dim input is null."),
                      return false);
    AscendString splitDimType;
    FUSION_PASS_CHECK(splitDimPair.first->GetType(splitDimType) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get split dim type failed."), return false);
    FUSION_PASS_CHECK(splitDimType != CONST, OP_LOGW(splitNodeName_.GetString(), "split dim is not Const."),
                      return false);

    int32_t splitAxis = 0;
    FUSION_PASS_CHECK(!GetAxisValue(splitNode, GetSplitDimInputIdx(), splitAxis),
                      OP_LOGW(splitNodeName_.GetString(), "get split axis failed."), return false);

    auto concatDimPair = concatNode_->GetInDataNodesAndPortIndexs(GetConcatDimInputIdx());
    FUSION_PASS_CHECK(concatDimPair.first == nullptr, OP_LOGW(splitNodeName_.GetString(), "concat dim input is null."),
                      return false);
    AscendString concatDimType;
    FUSION_PASS_CHECK(concatDimPair.first->GetType(concatDimType) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get concat dim type failed."), return false);
    FUSION_PASS_CHECK(concatDimType != CONST, OP_LOGW(splitNodeName_.GetString(), "concat dim is not Const."),
                      return false);

    int32_t concatAxis = 0;
    FUSION_PASS_CHECK(!GetAxisValue(*concatNode_, GetConcatDimInputIdx(), concatAxis),
                      OP_LOGW(splitNodeName_.GetString(), "get concat axis failed."), return false);
    FUSION_PASS_CHECK(concatAxis != splitAxis, OP_LOGW(splitNodeName_.GetString(), "split axis != concat axis."),
                      return false);

    TensorDesc fmapDesc;
    FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(INPUT_FMAP_INDEX, fmapDesc) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get fmap desc failed."), return false);
    std::string fmtStr = TypeUtils::FormatToAscendString(fmapDesc.GetOriginFormat()).GetString();
    FUSION_PASS_CHECK(fmtStr.find('C') == std::string::npos,
                      OP_LOGW(splitNodeName_.GetString(), "format has no C dim."), return false);
    int32_t axisPos = GetFormatAxisPos(fmapDesc.GetOriginFormat(), 'C');
    if (concatAxis == AXIS_FROM_END) {
        FUSION_PASS_CHECK(axisPos != NHWC_C_POSITION, OP_LOGW(splitNodeName_.GetString(), "axis=-1 only for NHWC."),
                          return false);
        return true;
    }
    FUSION_PASS_CHECK(concatAxis != axisPos, OP_LOGW(splitNodeName_.GetString(), "axis not on C dim."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::CheckFormatsConsistent(const GNode& splitNode) const
{
    TensorDesc splitInDesc;
    FUSION_PASS_CHECK(splitNode.GetInputDesc(GetSplitDataInputIdx(), splitInDesc) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get split data desc failed."), return false);
    TensorDesc concatOutDesc;
    FUSION_PASS_CHECK(concatNode_->GetOutputDesc(OUTPUT_INDEX, concatOutDesc) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get concat output desc failed."), return false);
    TensorDesc fmapDesc;
    FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(INPUT_FMAP_INDEX, fmapDesc) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get conv fmap desc failed."), return false);
    Format splitFmt = splitInDesc.GetOriginFormat();
    FUSION_PASS_CHECK(splitFmt != concatOutDesc.GetOriginFormat(),
                      OP_LOGW(splitNodeName_.GetString(), "split format is not equal to concat."), return false);
    FUSION_PASS_CHECK(splitFmt != fmapDesc.GetOriginFormat(),
                      OP_LOGW(splitNodeName_.GetString(), "split format is not equal to conv2d."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::CheckNonFmapDtypes() const
{
    for (size_t n = static_cast<size_t>(INPUT_FILTER_INDEX); n < convNodes_[FIRST_BRANCH_IDX].GetInputsSize(); ++n) {
        auto inPair = convNodes_[FIRST_BRANCH_IDX].GetInDataNodesAndPortIndexs(static_cast<int32_t>(n));
        if (inPair.first == nullptr) {
            continue;
        }
        TensorDesc bDesc;
        FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(static_cast<int32_t>(n), bDesc) != GRAPH_SUCCESS,
                          OP_LOGW(splitNodeName_.GetString(), "get conv input %zu desc failed.", n), return false);
        FUSION_PASS_CHECK(DATA_TYPE_IN.find(bDesc.GetDataType()) == DATA_TYPE_IN.end(),
                          OP_LOGW(splitNodeName_.GetString(), "conv input %zu dtype not supported.", n), return false);
    }
    return true;
}

bool SplitConv2dConcatFusionPass::MeetRequirements(const GNode& splitNode)
{
    FUSION_PASS_CHECK(splitNode.GetName(splitNodeName_) != GRAPH_SUCCESS,
                      OP_LOGW(FUSION_NAME, "get split name failed."), return false);
    OP_LOGD(splitNodeName_.GetString(), "Begin to do SplitConv2dConcatFusionPass.");
    AscendString splitType;
    FUSION_PASS_CHECK(splitNode.GetType(splitType) != GRAPH_SUCCESS, OP_LOGW(FUSION_NAME, "get split type failed."),
                      return false);
    isSplitV_ = (splitType == SPLIT_V);

    FUSION_PASS_CHECK(!AnalyzeMidLayer(splitNode), OP_LOGD(splitNodeName_.GetString(), "analyze mid layer failed."),
                      return false);
    FUSION_PASS_CHECK(concatNode_->GetInputsSize() != convNodes_.size() + CONCAT_DIM_EXTRA_INPUT_CNT,
                      OP_LOGW(splitNodeName_.GetString(), "concat input count mismatch."), return false);
    FUSION_PASS_CHECK(!CheckConcatDataInputs(), OP_LOGD(splitNodeName_.GetString(), "check concat data inputs failed."),
                      return false);
    FUSION_PASS_CHECK(!VerifySptCcatAxis(splitNode), OP_LOGD(splitNodeName_.GetString(), "verify axis failed."),
                      return false);
    FUSION_PASS_CHECK(!CheckFormatsConsistent(splitNode), OP_LOGD(splitNodeName_.GetString(), "check formats failed."),
                      return false);
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::GetConvDescInfo(convNodes_[FIRST_BRANCH_IDX], convDescInfo),
                      OP_LOGW(splitNodeName_.GetString(), "get conv desc info failed."), return false);
    FUSION_PASS_CHECK(!CheckNonFmapDtypes(), OP_LOGD(splitNodeName_.GetString(), "check dtype failed."), return false);

    TensorDesc weightDesc;
    FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(INPUT_FILTER_INDEX, weightDesc) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get weight desc failed."), return false);
    weightAxisPos_ = GetFormatAxisPos(weightDesc.GetOriginFormat(), 'N');

    FUSION_PASS_CHECK(splitNode.GetInputDesc(GetSplitDataInputIdx(), fmapDesc_) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get split data desc failed."), return false);
    FUSION_PASS_CHECK(concatNode_->GetOutputDesc(OUTPUT_INDEX, outputDesc_) != GRAPH_SUCCESS,
                      OP_LOGW(splitNodeName_.GetString(), "get concat output desc failed."), return false);

    groups_ = static_cast<int64_t>(convNodes_.size());
    return true;
}

std::set<AscendString> SplitConv2dConcatFusionPass::GetNodeTypes() const { return {SPLIT, SPLIT_V}; }

Status SplitConv2dConcatFusionPass::SafeRemoveConstNode(GraphPtr& graph, GNode& constNode) const
{
    auto consumers = constNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    if (consumers.size() != SINGLE_REF_CNT) {
        OP_LOGD(splitNodeName_.GetString(), "const node has %zu consumers, skip remove.", consumers.size());
        return SUCCESS;
    }
    FUSION_PASS_CHECK(graph->RemoveNode(constNode) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "remove const node failed."), return FAILED);
    return SUCCESS;
}

Status SplitConv2dConcatFusionPass::ConvFusionPreImpl(GraphPtr& graph, GNode& splitNode, CustomPassContext& passContext)
{
    auto dimPair = splitNode.GetInDataNodesAndPortIndexs(GetSplitDimInputIdx());
    if (dimPair.first != nullptr) {
        GNode dimNode = *dimPair.first;
        FUSION_PASS_CHECK(SafeRemoveConstNode(graph, dimNode) != SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "remove split dim node failed."), return FAILED);
    }
    if (isSplitV_) {
        auto sizePair = splitNode.GetInDataNodesAndPortIndexs(SPLITV_SIZE_SPLITS_INPUT_IDX);
        if (sizePair.first != nullptr) {
            GNode sizeNode = *sizePair.first;
            FUSION_PASS_CHECK(SafeRemoveConstNode(graph, sizeNode) != SUCCESS,
                              OP_LOGE(splitNodeName_.GetString(), "remove size_splits node failed."), return FAILED);
        }
    }
    auto concatDimPair = concatNode_->GetInDataNodesAndPortIndexs(GetConcatDimInputIdx());
    if (concatDimPair.first != nullptr) {
        GNode concatDimNode = *concatDimPair.first;
        FUSION_PASS_CHECK(SafeRemoveConstNode(graph, concatDimNode) != SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "remove concat dim node failed."), return FAILED);
    }
    return SUCCESS;
}

bool SplitConv2dConcatFusionPass::ConvFusionReplaceImpl(GraphPtr& graph, GNode& splitNode,
                                                        CustomPassContext& passContext)
{
    return DefaultConvFusionReplaceImpl(splitNode, passContext);
}

std::unique_ptr<SubgraphBoundary> SplitConv2dConcatFusionPass::ConstructBoundary(const GNode& splitNode)
{
    auto boundary = std::make_unique<SubgraphBoundary>();
    FUSION_PASS_CHECK_NOLOG(
        !ConvFusionUtilsPass::AddSubgraphInput(boundary, splitNode, GetSplitDataInputIdx(), BOUNDARY_FMAP_INPUT_IDX),
        return nullptr);
    for (size_t i = 0; i < convNodes_.size(); ++i) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPass::AddSubgraphInput(boundary, convNodes_[i], INPUT_FILTER_INDEX,
                                                   BOUNDARY_FILTER_INPUT_BASE + static_cast<int64_t>(i)),
            return nullptr);
    }
    if (hasBias_) {
        for (size_t i = 0; i < convNodes_.size(); ++i) {
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(
                    boundary, convNodes_[i], INPUT_BIAS_INDEX,
                    static_cast<int64_t>(convNodes_.size()) + BOUNDARY_FILTER_INPUT_BASE + static_cast<int64_t>(i)),
                return nullptr);
        }
    }
    FUSION_PASS_CHECK_NOLOG(
        !ConvFusionUtilsPass::AddSubgraphOutput(boundary, *concatNode_, OUTPUT_INDEX, BOUNDARY_OUTPUT_IDX),
        return nullptr);
    return boundary;
}

bool SplitConv2dConcatFusionPass::BuildHostConcatNode(es::EsGraphBuilder& graphBuilder,
                                                      const std::vector<es::EsTensorHolder>& inputs, int32_t axis,
                                                      const AscendString& name, GNode& concatNode) const
{
    Graph* geGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    FUSION_PASS_CHECK(geGraph == nullptr, OP_LOGE(splitNodeName_.GetString(), "get replacement graph failed."),
                      return false);

    std::vector<es::CompliantNodeBuilder::IrInputDef> concatInputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
        concatInputs.push_back({"x", es::CompliantNodeBuilder::kEsIrInputDynamic, ""});
    }
    concatInputs.push_back({"concat_dim", es::CompliantNodeBuilder::kEsIrInputRequired, ""});

    concatNode = es::CompliantNodeBuilder(geGraph)
                     .OpType(CONCAT_HOST_OP.GetString())
                     .Name(name.GetString())
                     .IrDefInputs(concatInputs)
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .InstanceDynamicInputNum("x", static_cast<int32_t>(inputs.size()))
                     .Build();

    int64_t nAttr = static_cast<int64_t>(inputs.size());
    FUSION_PASS_CHECK(concatNode.SetAttr(ATTR_N, nAttr) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "set N attr for %s failed.", name.GetString()), return false);

    auto axisHolder = graphBuilder.CreateScalar(axis);
    int32_t dimIdx = static_cast<int32_t>(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        FUSION_PASS_CHECK(geGraph->AddDataEdge(*inputs[i].GetProducer(), inputs[i].GetProducerOutIndex(), concatNode,
                                               static_cast<int32_t>(i)) != GRAPH_SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "add host concat data edge failed."), return false);
    }
    FUSION_PASS_CHECK(geGraph->AddDataEdge(*axisHolder.GetProducer(), axisHolder.GetProducerOutIndex(), concatNode,
                                           dimIdx) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "add host concat dim edge failed."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::UpdateHostConcatDescs(GNode& concatNode, const TensorDesc& sampleDesc) const
{
    std::vector<int64_t> inShape = sampleDesc.GetOriginShape().GetDims();
    if (inShape.empty()) {
        inShape = sampleDesc.GetShape().GetDims();
    }
    FUSION_PASS_CHECK(inShape.empty(), OP_LOGE(splitNodeName_.GetString(), "sample desc shape is empty."),
                      return false);
    Format originFormat = sampleDesc.GetOriginFormat();
    if (originFormat == FORMAT_RESERVED || originFormat == FORMAT_NULL) {
        originFormat = sampleDesc.GetFormat();
    }
    DataType originDtype = sampleDesc.GetDataType();
    for (size_t i = 0; i < convNodes_.size(); ++i) {
        TensorDesc inDesc(Shape(inShape), originFormat, originDtype);
        inDesc.SetOriginFormat(originFormat);
        inDesc.SetOriginShape(Shape(inShape));
        FUSION_PASS_CHECK(concatNode.UpdateInputDesc(static_cast<int32_t>(i), inDesc) != GRAPH_SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "update host concat input desc failed."), return false);
    }

    TensorDesc outDesc = sampleDesc;
    outDesc.SetFormat(originFormat);
    outDesc.SetOriginFormat(originFormat);
    outDesc.SetShape(Shape(inShape));
    outDesc.SetOriginShape(Shape(inShape));
    FUSION_PASS_CHECK_NOLOG(!ExpandNDimInDesc(outDesc), return false);
    FUSION_PASS_CHECK(concatNode.UpdateOutputDesc(OUTPUT_INDEX, outDesc) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "update host concat output desc failed."), return false);

    TensorDesc dimDesc(Shape(), FORMAT_ND, DT_INT32);
    dimDesc.SetOriginFormat(FORMAT_ND);
    dimDesc.SetOriginShape(Shape());
    FUSION_PASS_CHECK(concatNode.UpdateInputDesc(static_cast<int32_t>(convNodes_.size()), dimDesc) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "update host concat dim desc failed."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::SetGroupConvAttrs(GNode& groupConv)
{
    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(
        !ConvFusionUtilsPass::GetConvBaseAttr(convNodes_[FIRST_BRANCH_IDX], baseAttrs, convDescInfo), return false);
    FUSION_PASS_CHECK(groupConv.SetAttr(STRIDES, baseAttrs.strides) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "set strides failed."), return false);
    FUSION_PASS_CHECK(groupConv.SetAttr(PADS, baseAttrs.pads) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "set pads failed."), return false);
    FUSION_PASS_CHECK(groupConv.SetAttr(DILATIONS, baseAttrs.dilations) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "set dilations failed."), return false);
    FUSION_PASS_CHECK(groupConv.SetAttr(GROUPS, groups_) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "set groups failed."), return false);
    FUSION_PASS_CHECK(groupConv.SetAttr(DATA_FORMAT, baseAttrs.dataFormat) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "set data_format failed."), return false);
    FUSION_PASS_CHECK(groupConv.SetAttr(OFFSET_X, baseAttrs.offsetX) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "set offset_x failed."), return false);
    if (baseAttrs.padding.GetLength() != 0) {
        FUSION_PASS_CHECK(groupConv.SetAttr(PADDING, baseAttrs.padding) != GRAPH_SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "set padding failed."), return false);
    }
    int64_t opImplModeEnum = 0;
    if (convNodes_[FIRST_BRANCH_IDX].GetAttr(OP_IMPL_MODE_ENUM, opImplModeEnum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(groupConv.SetAttr(OP_IMPL_MODE_ENUM, opImplModeEnum) != GRAPH_SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "set _op_impl_mode_enum failed."), return false);
    }
    return true;
}

bool SplitConv2dConcatFusionPass::UpdateGroupConvDescs(GNode& groupConv)
{
    FUSION_PASS_CHECK(groupConv.UpdateInputDesc(INPUT_FMAP_INDEX, fmapDesc_) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "update group conv fmap desc failed."), return false);

    TensorDesc filterDesc;
    FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(INPUT_FILTER_INDEX, filterDesc) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "get filter desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!ExpandNDimInDesc(filterDesc), return false);
    FUSION_PASS_CHECK(groupConv.UpdateInputDesc(INPUT_FILTER_INDEX, filterDesc) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "update group conv filter desc failed."), return false);

    if (hasBias_) {
        TensorDesc biasDesc;
        FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(INPUT_BIAS_INDEX, biasDesc) != GRAPH_SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "get bias desc failed."), return false);
        FUSION_PASS_CHECK_NOLOG(!ExpandNDimInDesc(biasDesc), return false);
        FUSION_PASS_CHECK(groupConv.UpdateInputDesc(INPUT_BIAS_INDEX, biasDesc) != GRAPH_SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "update group conv bias desc failed."), return false);
    }
    FUSION_PASS_CHECK(groupConv.UpdateOutputDesc(OUTPUT_INDEX, outputDesc_) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "update group conv output desc failed."), return false);
    return true;
}

bool SplitConv2dConcatFusionPass::BuildGroupConvNode(es::EsGraphBuilder& graphBuilder,
                                                     const std::vector<es::EsTensorHolder>& inputs, GNode& groupConv)
{
    Graph* geGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    FUSION_PASS_CHECK(geGraph == nullptr, OP_LOGE(splitNodeName_.GetString(), "get replacement graph failed."),
                      return false);
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::BuildConv2dNode(geGraph, "group_conv2d", inputs, groupConv),
                      OP_LOGE(splitNodeName_.GetString(), "build group conv2d failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!SetGroupConvAttrs(groupConv), return false);
    FUSION_PASS_CHECK_NOLOG(!UpdateGroupConvDescs(groupConv), return false);
    return true;
}

GraphUniqPtr SplitConv2dConcatFusionPass::Replacement(const GNode& splitNode)
{
    (void)splitNode;
    auto graphBuilder = es::EsGraphBuilder("replacement");
    auto fmap = graphBuilder.CreateInput(BOUNDARY_FMAP_INPUT_IDX);
    std::vector<es::EsTensorHolder> filters;
    std::vector<es::EsTensorHolder> biases;
    for (size_t i = 0; i < convNodes_.size(); ++i) {
        filters.push_back(graphBuilder.CreateInput(BOUNDARY_FILTER_INPUT_BASE + static_cast<int64_t>(i)));
    }
    if (hasBias_) {
        for (size_t i = 0; i < convNodes_.size(); ++i) {
            biases.push_back(graphBuilder.CreateInput(static_cast<int64_t>(convNodes_.size()) +
                                                      BOUNDARY_FILTER_INPUT_BASE + static_cast<int64_t>(i)));
        }
    }

    GNode filterConcatNode;
    FUSION_PASS_CHECK(
        !BuildHostConcatNode(graphBuilder, filters, weightAxisPos_, AscendString("weight_concat"), filterConcatNode),
        OP_LOGE(splitNodeName_.GetString(), "build weight host concat failed."), return nullptr);
    TensorDesc weightSample;
    FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(INPUT_FILTER_INDEX, weightSample) != GRAPH_SUCCESS,
                      OP_LOGE(splitNodeName_.GetString(), "get weight sample desc failed."), return nullptr);
    FUSION_PASS_CHECK(!UpdateHostConcatDescs(filterConcatNode, weightSample),
                      OP_LOGE(splitNodeName_.GetString(), "update weight host concat desc failed."), return nullptr);

    auto* filterTh = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(filterConcatNode, OUTPUT_INDEX);
    FUSION_PASS_CHECK(filterTh == nullptr, OP_LOGE(splitNodeName_.GetString(), "get filter concat holder failed."),
                      return nullptr);
    std::vector<es::EsTensorHolder> convInputs = {fmap, es::EsTensorHolder(filterTh)};

    if (hasBias_) {
        GNode biasConcatNode;
        FUSION_PASS_CHECK(
            !BuildHostConcatNode(graphBuilder, biases, BIAS_AXIS, AscendString("bias_concat"), biasConcatNode),
            OP_LOGE(splitNodeName_.GetString(), "build bias host concat failed."), return nullptr);
        TensorDesc biasSample;
        FUSION_PASS_CHECK(convNodes_[FIRST_BRANCH_IDX].GetInputDesc(INPUT_BIAS_INDEX, biasSample) != GRAPH_SUCCESS,
                          OP_LOGE(splitNodeName_.GetString(), "get bias sample desc failed."), return nullptr);
        FUSION_PASS_CHECK(!UpdateHostConcatDescs(biasConcatNode, biasSample),
                          OP_LOGE(splitNodeName_.GetString(), "update bias host concat desc failed."), return nullptr);
        auto* biasTh = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasConcatNode, OUTPUT_INDEX);
        FUSION_PASS_CHECK(biasTh == nullptr, OP_LOGE(splitNodeName_.GetString(), "get bias concat holder failed."),
                          return nullptr);
        convInputs.emplace_back(es::EsTensorHolder(biasTh));
    }

    GNode groupConv;
    FUSION_PASS_CHECK(!BuildGroupConvNode(graphBuilder, convInputs, groupConv),
                      OP_LOGE(splitNodeName_.GetString(), "build group conv failed."), return nullptr);
    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(groupConv, OUTPUT_INDEX);
    FUSION_PASS_CHECK(yHolder == nullptr, OP_LOGE(splitNodeName_.GetString(), "get group conv output holder failed."),
                      return nullptr);
    return graphBuilder.BuildAndReset({es::EsTensorHolder(yHolder)});
}

void SplitConv2dConcatFusionPass::PrintGraphStructure() const
{
    OP_LOGI(splitNodeName_.GetString(), "split_conv2d_concat fusion success: groups=%lld.", groups_);
}

#if GE_COMPILER_VERSION_NUM >= 90100000U
REG_FUSION_PASS(SplitConv2dConcatFusionPass).Stage(ge::CustomPassStage::kCompatibleInherited);
#endif
} // namespace Ops

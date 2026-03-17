/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"

#include "common/inc/error_util.h"
#include "max_pool_with_argmax_v3_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

static const std::initializer_list<DataType> SUPPORT_DTYPE_LIST = {DT_FLOAT, DT_FLOAT16, DT_BF16};

const std::string FUSION_PASS_NAME = "MaxPoolWithArgmaxV3FusionPass";
const int64_t CAPTURE_TENSOR_IDX_INPUT = 0l;
const int64_t CAPTURE_TENSOR_IDX_NODE = 1l;

std::vector<PatternUniqPtr> MaxPoolWithArgmaxV3FusionPass::Patterns()
{
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Enter Patterns for MaxPoolWithArgmaxV3FusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    auto graphBuilder = es::EsGraphBuilder(FUSION_PASS_NAME.c_str());

    auto x = graphBuilder.CreateInput(0);

    auto y1 = es::MaxPoolWithArgmaxV1(x);
    auto graph1 = graphBuilder.BuildAndReset({y1});
    auto pattern1 = std::make_unique<Pattern>(std::move(*graph1));
    pattern1->CaptureTensor({*x.GetProducer(), 0});
    pattern1->CaptureTensor({*y1.GetProducer(), 0});
    patternGraphs.emplace_back(std::move(pattern1));

    auto y2 = es::MaxPoolWithArgmaxV2(x);
    auto graph2 = graphBuilder.BuildAndReset({y2});
    auto pattern2 = std::make_unique<Pattern>(std::move(*graph2));
    pattern2->CaptureTensor({*x.GetProducer(), 0});
    pattern2->CaptureTensor({*y2.GetProducer(), 0});
    patternGraphs.emplace_back(std::move(pattern2));

    return patternGraphs;
}

bool MaxPoolWithArgmaxV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Enter MeetRequirements for MaxPoolWithArgmaxV3FusionPass");

    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, FUSION_PASS_NAME.c_str(), "Get platform_info failed.");
    const std::string soc = platform_info.str_info.short_soc_version;
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Platform short soc: %s", soc.c_str());
    if (!IsRegBase()) {
        OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Not regbase arch, no need fusion");
        return false;
    }

    NodeIo input;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(CAPTURE_TENSOR_IDX_INPUT, input) != SUCCESS, false, FUSION_PASS_NAME,
        "Failed to GetCaptrue tensor");

    NodeIo nodeIo;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(CAPTURE_TENSOR_IDX_NODE, nodeIo) != SUCCESS, false, FUSION_PASS_NAME,
        "Failed to GetCaptrue tensor");

    auto inputNode = input.node;
    TensorDesc inputDesc;
    inputNode.GetInputDesc(0, inputDesc);

    DataType inputDtype = inputDesc.GetDataType();
    auto dtypeIter = std::find(SUPPORT_DTYPE_LIST.begin(), SUPPORT_DTYPE_LIST.end(), inputDtype);

    if (dtypeIter == SUPPORT_DTYPE_LIST.end()) {
        OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Does not support input dtype %d.", inputDtype);
        return false;
    }

    return true;
}

GraphUniqPtr MaxPoolWithArgmaxV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Enter Replacement for MaxPoolWithArgmaxV3FusionPass");
    std::vector<SubgraphInput> subGraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subGraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subGraphInputs, inputShapes, inputDtypes, inputFormats);

    NodeIo nodeIo;
    if (match_result->GetCapturedTensor(CAPTURE_TENSOR_IDX_NODE, nodeIo) != SUCCESS) {
        OPS_LOG_E(FUSION_PASS_NAME.c_str(), "Failed to GetCaptrue tensor");
        return nullptr;
    }

    auto node = nodeIo.node;
    AscendString nodeType;
    node.GetType(nodeType);
    std::string nodeTypeStr = nodeType.GetString();

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto xInput =
        replaceGraphBuilder.CreateInput(0, "x", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());

    auto maxPoolWithArgmaxV3Output = es::MaxPoolWithArgmaxV3(xInput);

    GNode maxPoolWithArgmaxV3Node = *maxPoolWithArgmaxV3Output.GetProducer();

    Operator op = ge::OpDescUtils::CreateOperatorFromNode(node);

    const size_t DIM_SIZE4 = 4;

    std::vector<int64_t> ksizeList;
    if (op.GetAttr("ksize", ksizeList) != ge::GRAPH_SUCCESS) {
        OPS_LOG_W(FUSION_PASS_NAME.c_str(), "GetOpAttr ksizeList failed!");
        return nullptr;
    }
    if (ksizeList.size() != DIM_SIZE4) {
        OPS_LOG_W(FUSION_PASS_NAME.c_str(), "length of ksize must be equal to 4!");
        return nullptr;
    }

    std::vector<int64_t> stridesList;
    if (op.GetAttr("strides", stridesList) != ge::GRAPH_SUCCESS) {
        OPS_LOG_W(FUSION_PASS_NAME.c_str(), "GetOpAttr stridesList failed!");
        return nullptr;
    }
    if (stridesList.size() != DIM_SIZE4) {
        OPS_LOG_W(FUSION_PASS_NAME.c_str(), "length of strides must be equal to 4!");
        return nullptr;
    }

    bool isMaxPoolWithArgmaxV1 = (nodeTypeStr == "MaxPoolWithArgmaxV1");
    bool isMaxPoolWithArgmaxV2 = (nodeTypeStr == "MaxPoolWithArgmaxV2");

    if ((inputFormats[0] == ge::FORMAT_NCHW) && isMaxPoolWithArgmaxV2) {
        ksizeList = {ksizeList[2], ksizeList[3]};
        stridesList = {stridesList[2], stridesList[3]};
    } else {
        ksizeList = {ksizeList[1], ksizeList[2]};
        stridesList = {stridesList[1], stridesList[2]};
    }

    ge::AttrUtils::SetListInt(maxPoolWithArgmaxV3Node.GetOpDesc(), "ksize", ksizeList);
    ge::AttrUtils::SetListInt(maxPoolWithArgmaxV3Node.GetOpDesc(), "strides", stridesList);

    std::vector<int64_t> padsList;
    if (op.GetAttr("pads", padsList) != ge::GRAPH_SUCCESS) {
        OPS_LOG_W(FUSION_PASS_NAME.c_str(), "GetOpAttr padsList failed!");
        return nullptr;
    }
    if (padsList.size() != DIM_SIZE4) {
        OPS_LOG_W(FUSION_PASS_NAME.c_str(), "length of pads must be equal to 4!");
        return nullptr;
    }
    padsList = {padsList[1], padsList[2]};
    ge::AttrUtils::SetListInt(maxPoolWithArgmaxV3Node.GetOpDesc(), "pads", padsList);

    std::vector<int64_t> dilationList;
    if (op.GetAttr("dilation", dilationList) == ge::GRAPH_SUCCESS) {
        if (dilationList.size() != DIM_SIZE4) {
            OPS_LOG_W(FUSION_PASS_NAME.c_str(), "length of dilation must be equal to 4!");
            return nullptr;
        }
        if ((inputFormats[0] == ge::FORMAT_NCHW) && isMaxPoolWithArgmaxV2) {
            dilationList = {dilationList[2], dilationList[3]};
        } else {
            dilationList = {dilationList[1], dilationList[2]};
        }
        ge::AttrUtils::SetListInt(maxPoolWithArgmaxV3Node.GetOpDesc(), "dilation", dilationList);
    }

    if (inputFormats[0] == ge::FORMAT_NHWC) {
        ge::AttrUtils::SetStr(maxPoolWithArgmaxV3Node.GetOpDesc(), "data_format", "NHWC");
    } else if (inputFormats[0] == ge::FORMAT_NCHW) {
        ge::AttrUtils::SetStr(maxPoolWithArgmaxV3Node.GetOpDesc(), "data_format", "NCHW");
    } else {
        OPS_LOG_E(FUSION_PASS_NAME.c_str(), "Not support this data_format!");
        return nullptr;
    }

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({maxPoolWithArgmaxV3Output});

    if (InferShape(replaceGraph, subGraphInputs) != SUCCESS) {
        OPS_LOG_E(FUSION_PASS_NAME.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }

    TensorDesc argmaxDesc;
    maxPoolWithArgmaxV3Node.GetOutputDesc(1, argmaxDesc);
    argmaxDesc.SetDataType(ge::DT_INT32);
    maxPoolWithArgmaxV3Node.UpdateOutputDesc(1, argmaxDesc);

    if (!GeUtils::CheckNodeSupportOnAicore(maxPoolWithArgmaxV3Node)) {
        OPS_LOG_W(FUSION_PASS_NAME.c_str(), "Op Not Supported.");
        return nullptr;
    }

    return replaceGraph;
}

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subGraphInputs, std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
{
    for (const auto& subGraphInput : subGraphInputs) {
        auto matchNode = subGraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        AscendString nodeType;
        matchNode.node.GetType(nodeType);
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

static Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subGraphInputs)
{
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> inputShapes;
    for (const auto& subGraphInput : subGraphInputs) {
        auto matchNode = subGraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

REG_FUSION_PASS(MaxPoolWithArgmaxV3FusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace ops

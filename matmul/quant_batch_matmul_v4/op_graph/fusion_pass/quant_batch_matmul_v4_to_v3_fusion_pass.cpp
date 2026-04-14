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
#include "quant_batch_matmul_v4_to_v3_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

const std::string quantBatchMatmulV4ToV3FusionPassName = "QuantBatchMatmulV4ToV3FusionPass";
const int64_t quantBatchMatmulV4ToV3CaptureTensorIdx = 0l;
namespace {
static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraphInputs, std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtpyes, std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        AscendString nodeType;
        matchNode.node.GetType(nodeType);
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtpyes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}
}

std::vector<PatternUniqPtr> QuantBatchMatmulV4ToV3FusionPass::Patterns()
{
    OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Enter Patterns for QuantBatchMatmulV4ToV3FusionPass");
    std::vector<PatternUniqPtr> patternGraphs;
    auto graphBuilder = es::EsGraphBuilder(quantBatchMatmulV4ToV3FusionPassName.c_str());

    auto [x1, x2, bias, x1Scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, x2Table] = graphBuilder.CreateInputs<10>();
    // auto x1 = graphBuilder.CreateInput(0);
    // auto x2 = graphBuilder.CreateInput(1);
    // auto x1Scale = graphBuilder.CreateInput(2);
    // auto x2Scale = graphBuilder.CreateInput(3);
    // auto x1Offset = graphBuilder.CreateInput(4);
    // auto x2Offset = graphBuilder.CreateInput(5);
    // auto yOffset = graphBuilder.CreateInput(6);
    // auto x2Table = graphBuilder.CreateInput(7);
    // auto dtypeValue = static_cast<int64_t>(0);
    int dtype = -1;
    auto y = es::QuantBatchMatmulV4(x1, x2, bias, x1Scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, x2Table, dtype);

    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), 0});

    patternGraphs.emplace_back(std::move(pattern));
    return patternGraphs;
}

bool QuantBatchMatmulV4ToV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Enter MeetRequirements for QuantBatchMatmulV4ToV3FusionPass");

    // PlatformInfo platformInfo;
    // OptionalInfo optionalInfo;
    // OP_LOGE_IF(
    //     PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
    //     false, quantBatchMatmulV4ToV3FusionPassName.c_str(), "Get platform_info failed.");
    // const std::string soc = platformInfo.str_info.short_soc_version;
    // bool isPlatform910_93 = (soc == "Ascend910_93");
    // bool isPlatform950 = (soc == "Ascend950");
    // OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Platform short soc: %s", soc.c_str());
    // if (!(isPlatform910_93 || isPlatform950)) {
    //     OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Only support Ascend910_93 and Ascend950");
    //     return false;
    // }

    NodeIo y;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(quantBatchMatmulV4ToV3CaptureTensorIdx, y) != SUCCESS, false, quantBatchMatmulV4ToV3FusionPassName,
        "Failed to GetCaptrue tensor");

    auto yNode = y.node;
    AscendString nodeName;
    yNode.GetName(nodeName);

    TensorDesc x1Desc;
    yNode.GetInputDesc(0, x1Desc);
    TensorDesc x2Desc;
    yNode.GetInputDesc(1, x2Desc);
    TensorDesc x1ScaleDesc;
    auto x1ScaleResult = yNode.GetInputDesc(3, x1ScaleDesc);
    TensorDesc x2ScaleDesc;
    auto x2ScaleResult = yNode.GetInputDesc(4, x2ScaleDesc);
    TensorDesc yDesc;
    yNode.GetOutputDesc(0, yDesc);

    DataType x1Dtype = x1Desc.GetDataType();
    DataType x2Dtype = x2Desc.GetDataType();
    DataType yDtype = yDesc.GetDataType();

    OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "x1 dtype: %d, x2 dtype: %d, output dtype: %d",
             x1Dtype, x2Dtype, yDtype);

    bool isV4Supported = (x1Dtype == DT_FLOAT8_E4M3FN) &&
                       (x2Dtype == DT_FLOAT4_E2M1 || x2Dtype == DT_FLOAT) &&
                       (yDtype == DT_BF16 || yDtype == DT_FLOAT16);

    if (isV4Supported) {
        OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(),
                 "When x1's type is FLOAT8_E4M3FN, x2's type is FLOAT4_E2M1 or FLOAT, y's type is BF16 or FLOAT16, "
                 "there is no need for graph fusion");
        return false;
    }

    if (x1ScaleResult == SUCCESS && x2ScaleResult == SUCCESS) {
        bool isA8W8GBDtype = (x1Dtype == DT_INT8 && x2Dtype == DT_INT8 &&
                              x1ScaleDesc.GetDataType() == DT_FLOAT && x2ScaleDesc.GetDataType() == DT_FLOAT &&
                              yDtype == DT_BF16);
        auto x1Shape = x1Desc.GetOriginShape();
        auto x2Shape = x2Desc.GetOriginShape();
        auto x1ScaleShape = x1ScaleDesc.GetOriginShape();
        auto x2ScaleShape = x2ScaleDesc.GetOriginShape();
        bool isA8W8GBDim = x1Shape.GetDimNum() == x1ScaleShape.GetDimNum() && x2Shape.GetDimNum() == x2ScaleShape.GetDimNum();
        if (isA8W8GBDtype && isA8W8GBDim) {
            OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "In G-B quantification, there is no need for graph fusion");
            return false;
        }
    }

    return true;
}

GraphUniqPtr QuantBatchMatmulV4ToV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Enter Replacement for QuantBatchMatmulV4ToV3FusionPass");
    std::vector<SubgraphInput> subgraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    // if (inputShapes.size() < 2) {
    //     OPS_LOG_E(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Input size is insufficient.");
    //     return nullptr;
    // }

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    auto x1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    auto x2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1], inputShapes[1].GetDims());
    auto scale = replaceGraphBuilder.CreateInput(2, "scale", inputDtypes[4], inputFormats[4], inputShapes[4].GetDims());
    auto offset = replaceGraphBuilder.CreateInput(3, "offset", inputDtypes[7], inputFormats[7], inputShapes[7].GetDims());
    auto bias = replaceGraphBuilder.CreateInput(4, "bias", inputDtypes[2], inputFormats[2], inputShapes[2].GetDims());
    auto pertokenScale = replaceGraphBuilder.CreateInput(5, "pertokenScale", inputDtypes[3], inputFormats[3], inputShapes[3].GetDims());

    // TensorDesc x1OutputDesc;
    // x1.GetProducer()->GetOutputDesc(0, x1OutputDesc);
    // x1.GetProducer()->UpdateOutputDesc(0, x1OutputDesc);

    // TensorDesc x2OutputDesc;
    // x2.GetProducer()->GetOutputDesc(0, x2OutputDesc);
    // x2.GetProducer()->UpdateOutputDesc(0, x2OutputDesc);

    // auto dtypeValue = static_cast<int64_t>(0);
    // auto pertokenScale = scale;
    auto dtype = -1;
    auto transpose_x1 = false;
    auto transpose_x2 = false;
    auto group_size = -1;

    NodeIo quantBatchMatmulV4Node;
    if (match_result->GetCapturedTensor(0, quantBatchMatmulV4Node) != SUCCESS) {
        OPS_LOG_E(quantBatchMatmulV4ToV3FusionPassName.c_str(), "get QuantBatchMatmulV4 node failed.");
    }
    quantBatchMatmulV4Node.node.GetAttr("dtype", dtype);
    quantBatchMatmulV4Node.node.GetAttr("transpose_x1", transpose_x1);
    quantBatchMatmulV4Node.node.GetAttr("transpose_x2", transpose_x2);
    quantBatchMatmulV4Node.node.GetAttr("group_size", group_size);

    auto y = es::QuantBatchMatmulV3(x1, x2, scale, offset, bias, pertokenScale, dtype, transpose_x1, transpose_x2, group_size);
    GNode quantBatchMatmulV3Node = *y.GetProducer();

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({y});

    // if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
    //     OPS_LOG_E(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Infershape for replacement failed.");
    //     return nullptr;
    // }

    // auto v3Node = *y.GetProducer();
    // TensorDesc v3InputDesc;
    // v3Node.GetInputDesc(0, v3InputDesc);
    // v3InputDesc.SetDataType(inputDtypes[0]);
    // v3InputDesc.SetFormat(inputFormats[0]);
    // v3Node.UpdateInputDesc(0, v3InputDesc);

    // v3Node.GetInputDesc(1, v3InputDesc);
    // v3InputDesc.SetDataType(inputDtypes[1]);
    // v3InputDesc.SetFormat(inputFormats[1]);
    // v3Node.UpdateInputDesc(1, v3InputDesc);

    OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Replacement completed.");
    return replaceGraph;
}

// static Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
// {
//     OPS_LOG_D(quantBatchMatmulV4ToV3FusionPassName.c_str(), "Begin infershape for replacements.");
//     std::vector<Shape> inputShapes;
//     for (const auto& subgraphInput : subgraphInputs) {
//         auto matchNode = subgraphInput.GetAllInputs().at(0);
//         TensorDesc tensorDesc;
//         matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
//         inputShapes.emplace_back(tensorDesc.GetShape());
//     }
//     return GeUtils::InferShape(*replaceGraph, inputShapes);
// }

REG_FUSION_PASS(QuantBatchMatmulV4ToV3FusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_dynamic_quant_v2_fusion_pass.cpp
 * \brief Fusion pass for AddRmsNorm + Cast + DynamicQuant1 + DynamicQuant2 -> AddRmsNormDynamicQuantV2.
 */
#include "add_rms_norm_dynamic_quant_v2_fusion_pass.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <string>
#include <vector>

#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "external/ge_common/ge_api_types.h"
#include "common/inc/error_util.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
constexpr char kPassName[] = "AddRmsNormDynamicQuantV2FusionPass";
constexpr char kCastType[] = "Cast";
constexpr char kDynamicQuantType[] = "DynamicQuant";
constexpr char kPatternName[] = "AddRmsNormDynamicQuantV2FusionPass";
constexpr char kPatternSuffixWithSmooth1[] = "WithSmooth1";
constexpr char kPatternSuffixWithSmooth2[] = "WithSmooth2";

constexpr int64_t kAddRmsNormCaptureIdx = 0;
constexpr int64_t kCastCaptureIdx = 1;
constexpr int64_t kDynamicQuant1CaptureIdx = 2;
constexpr int64_t kDynamicQuant2CaptureIdx = 3;

constexpr int32_t kAddRmsNormX1Idx = 0;
constexpr int32_t kAddRmsNormX2Idx = 1;
constexpr int32_t kAddRmsNormGammaIdx = 2;
constexpr int32_t kAddRmsNormYOutIdx = 0;
constexpr int32_t kAddRmsNormXOutIdx = 2;

constexpr int32_t kCastInputIdx = 0;
constexpr int32_t kCastOutputIdx = 0;

constexpr int32_t kDynamicQuantInputIdx = 0;
constexpr int32_t kDynamicQuantSmoothScalesIdx = 1;
constexpr int32_t kDynamicQuantYOutIdx = 0;
constexpr int32_t kDynamicQuantScaleOutIdx = 1;

constexpr int32_t kFusedX1Idx = 0;
constexpr int32_t kFusedX2Idx = 1;
constexpr int32_t kFusedGammaIdx = 2;
constexpr int32_t kFusedSmoothScale1Idx = 3;
constexpr int32_t kFusedSmoothScale2Idx = 4;
constexpr int32_t kFusedBetaIdx = 5;

constexpr int32_t kFusedY1OutIdx = 0;
constexpr int32_t kFusedY2OutIdx = 1;
constexpr int32_t kFusedY3OutIdx = 2;
constexpr int32_t kFusedY4OutIdx = 3;
constexpr int32_t kFusedXOutIdx = 4;
constexpr int32_t kFusedScale1OutIdx = 5;
constexpr int32_t kFusedScale2OutIdx = 6;

constexpr int32_t NUM_TWO = 2;
constexpr int32_t NUM_THREE = 3;

const std::vector<DataType> kFp16Bf16Dtypes = {DT_FLOAT16, DT_BF16};
const std::vector<DataType> kFp32Dtypes = {DT_FLOAT};
const std::vector<DataType> kQuantOutDtypes = {DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN};

static bool IsDtypeSupported(DataType dtype, const std::vector<DataType>& supportedList)
{
    return std::find(supportedList.begin(), supportedList.end(), dtype) != supportedList.end();
}

static bool IsTargetPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
               false, kPassName, "Get platform_info failed.");
    const std::string soc = platformInfo.str_info.short_soc_version;
    const bool isPlatform910B = (soc == "Ascend910B");
    const bool isPlatform950 = (soc == "Ascend950");
    OPS_LOG_D(kPassName, "Platform short soc: %s", soc.c_str());
    if (!isPlatform910B && !isPlatform950) {
        OPS_LOG_D(kPassName, "Platform %s is not supported, only Ascend910B and Ascend950.", soc.c_str());
        return false;
    }
    return true;
}

static bool InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
{
    OPS_LOG_D(kPassName, "Begin infershape for replacements.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        const auto allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            OPS_LOG_E(kPassName, "subgraph input is empty.");
            return FAILED;
        }
        TensorDesc tensorDesc;
        const auto matchNode = allInputs.at(0);
        if (matchNode.node.GetInputDesc(matchNode.index, tensorDesc) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName, "get subgraph input desc failed.");
            return FAILED;
        }
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

static bool IsAddRmsNormYConsumersValid(const GNode& addRmsNormNode)
{
    auto yConsumers = addRmsNormNode.GetOutDataNodesAndPortIndexs(kAddRmsNormYOutIdx);
    const size_t consumerCount = yConsumers.size();
    if (consumerCount != NUM_TWO && consumerCount != NUM_THREE) {
        OPS_LOG_D(kPassName, "AddRmsNorm output y has %zu consumers, only 2 or 3 are supported.", consumerCount);
        return false;
    }
    int32_t castCount = 0;
    int32_t dynamicQuantCount = 0;
    for (const auto& [consumerNode, port] : yConsumers) {
        (void)port;
        AscendString nodeType;
        consumerNode->GetType(nodeType);
        const std::string typeStr = nodeType.GetString();
        if (typeStr == kCastType) {
            ++castCount;
        } else if (typeStr == kDynamicQuantType) {
            ++dynamicQuantCount;
        }
    }
    if (castCount != 1 || (dynamicQuantCount != 2 && dynamicQuantCount != 1)) {
        OPS_LOG_D(kPassName, "AddRmsNorm output y must have one Cast and one or two DynamicQuant consumers.");
        return false;
    }
    return true;
}

static bool IsCastDtypeValid(const GNode& castNode)
{
    TensorDesc inputDesc;
    castNode.GetInputDesc(kCastInputIdx, inputDesc);
    TensorDesc outputDesc;
    castNode.GetOutputDesc(kCastOutputIdx, outputDesc);
    if (!IsDtypeSupported(inputDesc.GetDataType(), kFp16Bf16Dtypes)) {
        OPS_LOG_D(kPassName, "Cast input dtype %d is not supported, only fp16/bf16.", inputDesc.GetDataType());
        return false;
    }
    if (!IsDtypeSupported(outputDesc.GetDataType(), kFp32Dtypes)) {
        OPS_LOG_D(kPassName, "Cast output dtype %d is not supported, only fp32.", outputDesc.GetDataType());
        return false;
    }
    return true;
}

static bool GetDynamicQuantDstType(const GNode& dynamicQuantNode, int64_t& dstType)
{
    if (dynamicQuantNode.GetAttr("dst_type", dstType) != SUCCESS) {
        OPS_LOG_D(kPassName, "DynamicQuant node has no dst_type attr, use default DT_INT8.");
    }
    return true;
}

static bool IsDynamicQuantDtypeValid(const GNode& dynamicQuantNode)
{
    TensorDesc inputDesc;
    dynamicQuantNode.GetInputDesc(kDynamicQuantInputIdx, inputDesc);
    TensorDesc outputDesc;
    dynamicQuantNode.GetOutputDesc(kDynamicQuantYOutIdx, outputDesc);
    if (!IsDtypeSupported(inputDesc.GetDataType(), kFp16Bf16Dtypes)) {
        OPS_LOG_D(kPassName, "DynamicQuant input dtype %d is not supported, only fp16/bf16.", inputDesc.GetDataType());
        return false;
    }
    if (!IsDtypeSupported(outputDesc.GetDataType(), kQuantOutDtypes)) {
        OPS_LOG_D(kPassName, "DynamicQuant output dtype %d is not supported.", outputDesc.GetDataType());
        return false;
    }
    int64_t dstType = static_cast<int64_t>(DT_INT8);
    (void)GetDynamicQuantDstType(dynamicQuantNode, dstType);
    if (outputDesc.GetDataType() != static_cast<DataType>(dstType)) {
        OPS_LOG_D(kPassName, "DynamicQuant output dtype %d does not match dst_type %ld.", outputDesc.GetDataType(),
                  dstType);
        return false;
    }
    return true;
}

static bool IsSmoothScalesDtypeValid(const GNode& addRmsNormNode, const GNode& dynamicQuantNode,
                                     int32_t smoothScalesIdx)
{
    TensorDesc smoothScalesDesc;
    if (dynamicQuantNode.GetInputDesc(smoothScalesIdx, smoothScalesDesc) != SUCCESS) {
        return true;
    }
    TensorDesc x1Desc;
    addRmsNormNode.GetInputDesc(kAddRmsNormX1Idx, x1Desc);
    if (smoothScalesDesc.GetDataType() != x1Desc.GetDataType()) {
        OPS_LOG_D(kPassName,
                  "AddRmsNorm x1 dtype %d and DynamicQuant smooth_scales dtype %d are different, do not fuse.",
                  x1Desc.GetDataType(), smoothScalesDesc.GetDataType());
        return false;
    }
    return true;
}

PatternUniqPtr MakePatternDoubleDynamicQuant()
{
    std::string patternName = std::string(kPatternName) + kPatternSuffixWithSmooth1 + kPatternSuffixWithSmooth2;
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
    auto inputs = graphBuilder.CreateInputs<5>();

    auto addRmsNormOut = es::AddRmsNorm(inputs[0], inputs[1], inputs[2]);
    auto castY = es::Cast(addRmsNormOut.y, DT_FLOAT);
    auto dynamicQuantOut1 = es::DynamicQuant(addRmsNormOut.y, inputs[3], nullptr, 2);
    auto dynamicQuantOut2 = es::DynamicQuant(addRmsNormOut.y, inputs[4], nullptr, 2);

    std::vector<es::EsTensorHolder> outputs = {dynamicQuantOut1.y,    dynamicQuantOut2.y, castY,
                                               addRmsNormOut.y,       addRmsNormOut.x,    dynamicQuantOut1.scale,
                                               dynamicQuantOut2.scale};

    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*addRmsNormOut.y.GetProducer(), kAddRmsNormYOutIdx})
        .CaptureTensor({*castY.GetProducer(), kCastOutputIdx})
        .CaptureTensor({*dynamicQuantOut1.y.GetProducer(), kDynamicQuantYOutIdx})
        .CaptureTensor({*dynamicQuantOut2.y.GetProducer(), kDynamicQuantYOutIdx});
    return pattern;
}

PatternUniqPtr MakePatternSingleDynamicQuant(bool hasSmooth1)
{
    std::string patternName = kPatternName;
    patternName = hasSmooth1 ? patternName + kPatternSuffixWithSmooth1 : patternName;
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
    auto inputs = graphBuilder.CreateInputs<4>();
    if (!hasSmooth1) {
        inputs[3] = nullptr;
    }

    auto addRmsNormOut = es::AddRmsNorm(inputs[0], inputs[1], inputs[2]);
    auto castY = es::Cast(addRmsNormOut.y, DT_FLOAT);
    auto dynamicQuantOut1 = es::DynamicQuant(addRmsNormOut.y, inputs[3], nullptr, 2);

    std::vector<es::EsTensorHolder> outputs = {dynamicQuantOut1.y, castY, addRmsNormOut.y, addRmsNormOut.x,
                                               dynamicQuantOut1.scale};

    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*addRmsNormOut.y.GetProducer(), kAddRmsNormYOutIdx})
        .CaptureTensor({*castY.GetProducer(), kCastOutputIdx})
        .CaptureTensor({*dynamicQuantOut1.y.GetProducer(), kDynamicQuantYOutIdx});
    return pattern;
}
} // namespace

std::vector<PatternUniqPtr> AddRmsNormDynamicQuantV2FusionPass::Patterns()
{
    OPS_LOG_D(kPassName, "Enter Patterns for AddRmsNormDynamicQuantV2FusionPass");
    std::vector<PatternUniqPtr> patternGraphs;
    patternGraphs.emplace_back(MakePatternSingleDynamicQuant(false));
    patternGraphs.emplace_back(MakePatternSingleDynamicQuant(true));
    patternGraphs.emplace_back(MakePatternDoubleDynamicQuant());
    OPS_LOG_D(kPassName, "Define Patterns success, size = %zu.", patternGraphs.size());
    return patternGraphs;
}

bool AddRmsNormDynamicQuantV2FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Enter MeetRequirements for AddRmsNormDynamicQuantV2FusionPass");
    if (!IsTargetPlatform()) {
        return false;
    }

    NodeIo addRmsNormNodeIo;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kAddRmsNormCaptureIdx, addRmsNormNodeIo) != SUCCESS, false, kPassName,
               "Failed to get AddRmsNorm node.");
    NodeIo castNodeIo;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCastCaptureIdx, castNodeIo) != SUCCESS, false, kPassName,
               "Failed to get Cast node.");
    NodeIo dynamicQuantNode1Io;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kDynamicQuant1CaptureIdx, dynamicQuantNode1Io) != SUCCESS, false,
               kPassName, "Failed to get DynamicQuant1 node.");

    const auto& addRmsNormNode = addRmsNormNodeIo.node;
    const auto& castNode = castNodeIo.node;
    const auto& dynamicQuantNode1 = dynamicQuantNode1Io.node;

    TensorDesc x1Desc;
    addRmsNormNode.GetInputDesc(kAddRmsNormX1Idx, x1Desc);
    int64_t dstType1 = static_cast<int64_t>(DT_INT8);
    (void)GetDynamicQuantDstType(dynamicQuantNode1, dstType1);
    if (!IsDtypeSupported(x1Desc.GetDataType(), kFp16Bf16Dtypes)) {
        return false;
    }
    if (!IsAddRmsNormYConsumersValid(addRmsNormNode)) {
        return false;
    }
    if (!IsCastDtypeValid(castNode)) {
        return false;
    }
    if (!IsDynamicQuantDtypeValid(dynamicQuantNode1)) {
        return false;
    }
    if (!IsSmoothScalesDtypeValid(addRmsNormNode, dynamicQuantNode1, kDynamicQuantSmoothScalesIdx)) {
        return false;
    }

    NodeIo dynamicQuantNode2Io;
    if (matchResult->GetCapturedTensor(kDynamicQuant2CaptureIdx, dynamicQuantNode2Io) == SUCCESS) {
        const auto& dynamicQuantNode2 = dynamicQuantNode2Io.node;
        if (!IsDynamicQuantDtypeValid(dynamicQuantNode2)) {
            return false;
        }
        int64_t dstType2 = static_cast<int64_t>(DT_INT8);
        (void)GetDynamicQuantDstType(dynamicQuantNode2, dstType2);
        if (dstType1 != dstType2) {
            return false;
        }
        if (!IsSmoothScalesDtypeValid(addRmsNormNode, dynamicQuantNode2, kDynamicQuantSmoothScalesIdx)) {
            return false;
        }
    }
    return true;
}

GraphUniqPtr AddRmsNormDynamicQuantV2FusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Enter Replacement for AddRmsNormDynamicQuantV2FusionPass");
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    NodeIo addRmsNormNodeIo;
    if (matchResult->GetCapturedTensor(kAddRmsNormCaptureIdx, addRmsNormNodeIo) != SUCCESS) {
        return nullptr;
    }
    NodeIo castNodeIo;
    if (matchResult->GetCapturedTensor(kCastCaptureIdx, castNodeIo) != SUCCESS) {
        return nullptr;
    }
    NodeIo dynamicQuantNode1Io;
    if (matchResult->GetCapturedTensor(kDynamicQuant1CaptureIdx, dynamicQuantNode1Io) != SUCCESS) {
        return nullptr;
    }
    NodeIo dynamicQuantNode2Io;
    const bool hasDynamicQuant2 = matchResult->GetCapturedTensor(kDynamicQuant2CaptureIdx, dynamicQuantNode2Io) ==
                                  SUCCESS;

    const auto& addRmsNormNode = addRmsNormNodeIo.node;
    const auto& castNode = castNodeIo.node;
    const auto& dynamicQuantNode1 = dynamicQuantNode1Io.node;
    const auto& dynamicQuantNode2 = dynamicQuantNode2Io.node;

    float epsilon = 1e-6f;
    addRmsNormNode.GetAttr("epsilon", epsilon);

    TensorDesc x1Desc;
    addRmsNormNode.GetInputDesc(kAddRmsNormX1Idx, x1Desc);
    TensorDesc x2Desc;
    addRmsNormNode.GetInputDesc(kAddRmsNormX2Idx, x2Desc);
    TensorDesc gammaDesc;
    addRmsNormNode.GetInputDesc(kAddRmsNormGammaIdx, gammaDesc);

    TensorDesc smoothScale1Desc;
    const bool hasSmoothScale1 = (dynamicQuantNode1.GetInputDesc(kDynamicQuantSmoothScalesIdx, smoothScale1Desc) ==
                                  SUCCESS);
    TensorDesc smoothScale2Desc;
    if (hasDynamicQuant2) {
        dynamicQuantNode2.GetInputDesc(kDynamicQuantSmoothScalesIdx, smoothScale2Desc);
    }

    int64_t dstType = static_cast<int64_t>(DT_INT8);
    (void)GetDynamicQuantDstType(dynamicQuantNode1, dstType);

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    int boundaryInputIndex = 0;
    auto rX1 = replaceGraphBuilder.CreateInput(boundaryInputIndex++, "x1", x1Desc.GetDataType(), x1Desc.GetFormat(),
                                               x1Desc.GetShape().GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(boundaryInputIndex++, "x2", x2Desc.GetDataType(), x2Desc.GetFormat(),
                                               x2Desc.GetShape().GetDims());
    auto rGamma = replaceGraphBuilder.CreateInput(boundaryInputIndex++, "gamma", gammaDesc.GetDataType(),
                                                  gammaDesc.GetFormat(), gammaDesc.GetShape().GetDims());
    es::EsTensorHolder rSmoothScale1 = nullptr;
    if (hasSmoothScale1) {
        rSmoothScale1 = replaceGraphBuilder.CreateInput(boundaryInputIndex++, "smooth_scale1",
                                                        smoothScale1Desc.GetDataType(), smoothScale1Desc.GetFormat(),
                                                        smoothScale1Desc.GetShape().GetDims());
    }
    es::EsTensorHolder rSmoothScale2 = nullptr;
    if (hasDynamicQuant2) {
        rSmoothScale2 = replaceGraphBuilder.CreateInput(boundaryInputIndex++, "smooth_scale2",
                                                        smoothScale2Desc.GetDataType(), smoothScale2Desc.GetFormat(),
                                                        smoothScale2Desc.GetShape().GetDims());
    }

    auto fusedOut = es::AddRmsNormDynamicQuantV2(rX1, rX2, rGamma, rSmoothScale1, rSmoothScale2, nullptr, epsilon,
                                                 std::vector<uint8_t>{}, dstType);
    GNode fusedNode = *fusedOut.y1.GetProducer();

    fusedNode.UpdateInputDesc(kFusedX1Idx, x1Desc);
    fusedNode.UpdateInputDesc(kFusedX2Idx, x2Desc);
    fusedNode.UpdateInputDesc(kFusedGammaIdx, gammaDesc);
    if (hasSmoothScale1) {
        fusedNode.UpdateInputDesc(kFusedSmoothScale1Idx, smoothScale1Desc);
    }
    if (hasDynamicQuant2) {
        fusedNode.UpdateInputDesc(kFusedSmoothScale2Idx, smoothScale2Desc);
    }

    TensorDesc y1Desc;
    dynamicQuantNode1.GetOutputDesc(kDynamicQuantYOutIdx, y1Desc);
    fusedNode.UpdateOutputDesc(kFusedY1OutIdx, y1Desc);

    TensorDesc y2Desc;
    if (hasDynamicQuant2) {
        dynamicQuantNode2.GetOutputDesc(kDynamicQuantYOutIdx, y2Desc);
    } else {
        y2Desc = y1Desc;
        y2Desc.SetShape(Shape({1}));
    }
    fusedNode.UpdateOutputDesc(kFusedY2OutIdx, y2Desc);

    TensorDesc scale1Desc;
    dynamicQuantNode1.GetOutputDesc(kDynamicQuantScaleOutIdx, scale1Desc);
    fusedNode.UpdateOutputDesc(kFusedScale1OutIdx, scale1Desc);

    TensorDesc scale2Desc;
    if (hasDynamicQuant2) {
        dynamicQuantNode2.GetOutputDesc(kDynamicQuantScaleOutIdx, scale2Desc);
    } else {
        scale2Desc = scale1Desc;
        scale2Desc.SetShape(Shape({1}));
    }
    fusedNode.UpdateOutputDesc(kFusedScale2OutIdx, scale2Desc);

    TensorDesc y3Desc;
    castNode.GetOutputDesc(kCastOutputIdx, y3Desc);
    fusedNode.UpdateOutputDesc(kFusedY3OutIdx, y3Desc);

    TensorDesc xOutDesc;
    addRmsNormNode.GetOutputDesc(kAddRmsNormXOutIdx, xOutDesc);
    fusedNode.UpdateOutputDesc(kFusedXOutIdx, xOutDesc);

    TensorDesc y4Desc;
    addRmsNormNode.GetOutputDesc(kAddRmsNormYOutIdx, y4Desc);
    fusedNode.UpdateOutputDesc(kFusedY4OutIdx, y4Desc);

    std::vector<es::EsTensorHolder> replaceOutputs = {fusedOut.y1, fusedOut.y2,     fusedOut.y3,    fusedOut.y4,
                                                      fusedOut.x,  fusedOut.scale1, fusedOut.scale2};

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset(replaceOutputs);
    const auto inferStatus = InferShape(replaceGraph, subgraphInputs);
    if (inferStatus != SUCCESS) {
        return nullptr;
    }
    return replaceGraph;
}

REG_FUSION_PASS(AddRmsNormDynamicQuantV2FusionPass).Stage(CustomPassStage::kAfterInferShape);
} // namespace ops

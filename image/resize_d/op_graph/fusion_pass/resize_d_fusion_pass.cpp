/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "resize_d_fusion_pass.h"

#include <algorithm>
#include <string>
#include <vector>

#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/es_graph_builder.h"

#include "common/inc/error_util.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief Define fusion resize_d pattern
 * @details Replace single ResizeD with target op:
 *
 *  linear (x is 4D [N, C, 1, W]):
 *        x                              x
 *        |                              |
 *      ResizeD                       Squeeze(axis=2)
 *        |                              |
 *        y                    ==>    ResizeLinear
 *                                       |
 *                                   Unsqueeze(axes=2)
 *                                       |
 *                                       y
 *
 *  cubic (x is 4D, data_format NCHW):
 *        x                              x
 *        |                              |
 *      ResizeD                    ResizeBicubicV2
 *        |                              |
 *        y                              y
 *
 *  cubic (x is 4D, data_format HWNC):
 *        x                              x
 *        |                              |
 *      ResizeD                 Transpose(perm=[2, 3, 0, 1])
 *        |                              |
 *        y                    ==>    ResizeBicubicV2
 *                                       |
 *                                       y
 */

namespace ops {
namespace {
const std::string kPassName = "ResizeDFusionPass";
constexpr int kCaptureIdxResizeDNode = 0;
constexpr int kResizeDXIndex = 0;
constexpr int64_t kUnknownRankDim = -2;
constexpr size_t kDimC = 1;
constexpr size_t kDimH = 2;
constexpr size_t kDimW = 3;
constexpr size_t kDimsNum4D = 4;
constexpr size_t kSqueezeAxis = 2;
constexpr size_t kPermNum = 4;
constexpr size_t kSizesNumLinear = 1;
constexpr size_t kSizesNumCubic = 2;
constexpr int kTargetXIndex = 0;
constexpr int kTargetSizeIndex = 1;
const std::vector<int64_t> kHwnc2NchwPerm = {2, 3, 0, 1};
const std::vector<std::string> kSupportedModes = {"linear", "cubic"};
const std::vector<DataType> kSupportedDtypes = {DT_FLOAT, DT_FLOAT16, DT_BF16};

// The original pass only fuses on regbase arch (IsRegBase, i.e. NpuArch DAV_3510 / DAV_5102). On the
// new framework these map to short soc versions Ascend950 / MC62CM12A respectively, consistent with the
// other passes migrated from IsRegBase (e.g. max_pool_v3).
bool IsRegbasePlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
               false, kPassName.c_str(), "Get platform_info failed.");
    const std::string socVersion = platformInfo.str_info.short_soc_version;
    const bool isRegbasePlatform = (socVersion == "Ascend950") || (socVersion == "MC62CM12A");
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s, is_regbase: %d.", socVersion.c_str(), isRegbasePlatform);
    return isRegbasePlatform;
}

bool IsUnknownRankShape(const std::vector<int64_t>& dims) { return (dims.size() == 1) && (dims[0] == kUnknownRankDim); }

bool IsSupportedDtype(const DataType& dtype)
{
    return std::find(kSupportedDtypes.begin(), kSupportedDtypes.end(), dtype) != kSupportedDtypes.end();
}

std::string GetModeName(const GNode& resizeDNode)
{
    AscendString modeName;
    if (resizeDNode.GetAttr("mode", modeName) != SUCCESS) {
        return "";
    }
    return std::string(modeName.GetString());
}

std::string GetDataFormat(const GNode& resizeDNode)
{
    AscendString dataFormat;
    if (resizeDNode.GetAttr("data_format", dataFormat) != SUCCESS) {
        return "";
    }
    return std::string(dataFormat.GetString());
}

std::vector<int64_t> GetSizesAttr(const GNode& resizeDNode)
{
    std::vector<int64_t> sizes;
    if (resizeDNode.GetAttr("sizes", sizes) != SUCCESS) {
        return {};
    }
    return sizes;
}

std::vector<float> GetScalesAttr(const GNode& resizeDNode, const size_t defaultNum)
{
    std::vector<float> scales(defaultNum, 0.0f);
    if (resizeDNode.GetAttr("scales", scales) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Get attr scales failed, set to default.");
    }
    return scales;
}

// Checks for linear mode, as original CheckResizeLinearSupport.
bool CheckLinearSupport(const GNode& resizeDNode, const TensorDesc& xDesc, const TensorDesc& yDesc)
{
    if (!IsSupportedDtype(xDesc.GetDataType())) {
        OPS_LOG_D(kPassName.c_str(), "Linear mode x dtype is not float32, float16 or bfloat16.");
        return false;
    }
    const std::vector<int64_t> xDims = xDesc.GetShape().GetDims();
    if (!IsUnknownRankShape(xDims)) {
        if (xDims.size() != kDimsNum4D) {
            OPS_LOG_D(kPassName.c_str(), "Linear mode x shape is not 4D.");
            return false;
        }
        if ((xDims[kDimC] == 0) || (xDims[kDimH] == 0) || (xDims[kDimW] == 0)) {
            OPS_LOG_D(kPassName.c_str(), "The second or third dim of x is 0.");
            return false;
        }
    }
    const std::vector<int64_t> sizes = GetSizesAttr(resizeDNode);
    if (sizes.size() != kSizesNumLinear) {
        OPS_LOG_D(kPassName.c_str(), "The size of sizes is not 1.");
        return false;
    }
    if (sizes[0] <= 0) {
        OPS_LOG_D(kPassName.c_str(), "The element of sizes is not greater than 0.");
        return false;
    }
    if (yDesc.GetDataType() != xDesc.GetDataType()) {
        OPS_LOG_D(kPassName.c_str(), "Y data type is not same as x data type.");
        return false;
    }
    const std::vector<int64_t> yDims = yDesc.GetShape().GetDims();
    if (!IsUnknownRankShape(yDims) && (yDims.size() != kDimsNum4D)) {
        OPS_LOG_D(kPassName.c_str(), "Linear mode y shape is not 4D.");
        return false;
    }
    const std::vector<float> scales = GetScalesAttr(resizeDNode, kSizesNumLinear);
    if (scales.size() != kSizesNumLinear) {
        OPS_LOG_D(kPassName.c_str(), "The size of scales is not 1.");
        return false;
    }
    return true;
}

// Checks for cubic mode, as original CheckResizeBicubicV2Support.
bool CheckCubicSupport(const GNode& resizeDNode, const TensorDesc& xDesc, const TensorDesc& yDesc)
{
    if (!IsSupportedDtype(xDesc.GetDataType())) {
        OPS_LOG_D(kPassName.c_str(), "Cubic mode x dtype is not float32, float16 or bfloat16.");
        return false;
    }
    if (xDesc.GetFormat() != FORMAT_NCHW) {
        OPS_LOG_D(kPassName.c_str(), "Cubic mode x format is not NCHW.");
        return false;
    }
    const std::vector<int64_t> xDims = xDesc.GetShape().GetDims();
    if (!IsUnknownRankShape(xDims) && (xDims.size() != kDimsNum4D)) {
        OPS_LOG_D(kPassName.c_str(), "Cubic mode x shape is not 4D.");
        return false;
    }
    const std::vector<int64_t> sizes = GetSizesAttr(resizeDNode);
    if (sizes.size() != kSizesNumCubic) {
        OPS_LOG_D(kPassName.c_str(), "The size of sizes is not 2.");
        return false;
    }
    if ((sizes[0] <= 0) || (sizes[1] <= 0)) {
        OPS_LOG_D(kPassName.c_str(), "The element of sizes is not greater than 0.");
        return false;
    }
    if (yDesc.GetDataType() != xDesc.GetDataType()) {
        OPS_LOG_D(kPassName.c_str(), "Y data type is not same as x data type.");
        return false;
    }
    if (yDesc.GetFormat() != xDesc.GetFormat()) {
        OPS_LOG_D(kPassName.c_str(), "Y format is not same as x format.");
        return false;
    }
    const std::vector<int64_t> yDims = yDesc.GetShape().GetDims();
    if (!IsUnknownRankShape(yDims) && (yDims.size() != kDimsNum4D)) {
        OPS_LOG_D(kPassName.c_str(), "Cubic mode y shape is not 4D.");
        return false;
    }
    const std::vector<float> scales = GetScalesAttr(resizeDNode, kSizesNumCubic);
    if (scales.size() != kSizesNumCubic) {
        OPS_LOG_D(kPassName.c_str(), "The size of scales is not 2.");
        return false;
    }
    return true;
}

TensorDesc MakeListDesc(const DataType& dataType, const int64_t elementNum)
{
    TensorDesc desc;
    desc.SetDataType(dataType);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    desc.SetShape(Shape({elementNum}));
    desc.SetOriginShape(Shape({elementNum}));
    return desc;
}

void UpdateConstOutputDesc(const es::EsTensorHolder& constTensor, const int64_t elementNum, const DataType& dataType)
{
    constTensor.GetProducer()->UpdateOutputDesc(0, MakeListDesc(dataType, elementNum));
}

// Builds Squeeze(axis=2) -> ResizeLinear -> Unsqueeze(axes=2) chain for linear mode.
es::EsTensorHolder BuildLinearChain(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& x,
                                    const es::EsTensorHolder& size, const TensorDesc& xDesc, const TensorDesc& yDesc,
                                    const bool alignCorners, const float scale)
{
    const bool xUnknownRank = IsUnknownRankShape(xDesc.GetShape().GetDims());
    const bool yUnknownRank = IsUnknownRankShape(yDesc.GetShape().GetDims());

    // Squeeze [N, C, 1, W] -> [N, C, W]
    auto squeezeOut = es::Squeeze(x, std::vector<int64_t>{static_cast<int64_t>(kSqueezeAxis)});
    GNode squeezeNode = *squeezeOut.GetProducer();
    squeezeNode.UpdateInputDesc(0, xDesc);
    TensorDesc squeezeDesc = xDesc;
    squeezeDesc.SetFormat(FORMAT_ND);
    squeezeDesc.SetOriginFormat(FORMAT_ND);
    if (!xUnknownRank) {
        std::vector<int64_t> squeezeDims = xDesc.GetShape().GetDims();
        squeezeDims.erase(squeezeDims.begin() + static_cast<int64_t>(kSqueezeAxis));
        squeezeDesc.SetShape(Shape(squeezeDims));
        squeezeDesc.SetOriginShape(Shape(squeezeDims));
    }
    squeezeNode.UpdateOutputDesc(0, squeezeDesc);

    // ResizeLinear [N, C, W] -> [N, C, W']
    auto resizeLinearOut = es::ResizeLinear(squeezeOut, size, alignCorners, scale);
    GNode resizeLinearNode = *resizeLinearOut.GetProducer();
    resizeLinearNode.UpdateInputDesc(kTargetXIndex, squeezeDesc);
    resizeLinearNode.UpdateInputDesc(kTargetSizeIndex, MakeListDesc(DT_INT32, kSizesNumLinear));
    TensorDesc linearYDesc = squeezeDesc;
    if (!yUnknownRank) {
        std::vector<int64_t> linearDims = yDesc.GetShape().GetDims();
        linearDims.erase(linearDims.begin() + static_cast<int64_t>(kSqueezeAxis));
        linearYDesc.SetShape(Shape(linearDims));
        linearYDesc.SetOriginShape(Shape(linearDims));
    }
    resizeLinearNode.UpdateOutputDesc(0, linearYDesc);

    // Unsqueeze [N, C, W'] -> [N, C, 1, W']
    auto unsqueezeOut = es::Unsqueeze(resizeLinearOut, std::vector<int64_t>{static_cast<int64_t>(kSqueezeAxis)});
    GNode unsqueezeNode = *unsqueezeOut.GetProducer();
    unsqueezeNode.UpdateInputDesc(0, linearYDesc);
    unsqueezeNode.UpdateOutputDesc(0, yDesc);
    return unsqueezeOut;
}

// Builds ResizeBicubicV2 chain for cubic mode, with Transpose when data_format is HWNC.
es::EsTensorHolder BuildCubicChain(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& x,
                                   const es::EsTensorHolder& size, const TensorDesc& xDesc, const TensorDesc& yDesc,
                                   const std::string& dataFormat, const bool alignCorners,
                                   const std::vector<float>& scales)
{
    es::EsTensorHolder targetInput = x;
    TensorDesc targetXDesc = xDesc;
    if (dataFormat == "HWNC") {
        // Transpose [H, W, N, C] -> [N, C, H, W] with perm [2, 3, 0, 1].
        auto permConst = graphBuilder.CreateConst(kHwnc2NchwPerm, std::vector<int64_t>{static_cast<int64_t>(kPermNum)});
        UpdateConstOutputDesc(permConst, kPermNum, DT_INT64);
        auto transposeOut = es::Transpose(x, permConst);
        GNode transposeNode = *transposeOut.GetProducer();
        transposeNode.UpdateInputDesc(0, xDesc);
        transposeNode.UpdateInputDesc(1, MakeListDesc(DT_INT64, kPermNum));
        TensorDesc transposeDesc = xDesc;
        if (!IsUnknownRankShape(xDesc.GetShape().GetDims())) {
            const std::vector<int64_t> xDims = xDesc.GetShape().GetDims();
            std::vector<int64_t> transposeDims;
            for (const int64_t permIdx : kHwnc2NchwPerm) {
                transposeDims.push_back(xDims[permIdx]);
            }
            transposeDesc.SetShape(Shape(transposeDims));
            transposeDesc.SetOriginShape(Shape(transposeDims));
        }
        transposeNode.UpdateOutputDesc(0, transposeDesc);
        targetInput = transposeOut;
        targetXDesc = transposeDesc;
    }

    auto targetOutput = es::ResizeBicubicV2(targetInput, size, alignCorners, scales);
    GNode targetNode = *targetOutput.GetProducer();
    targetNode.UpdateInputDesc(kTargetXIndex, targetXDesc);
    targetNode.UpdateInputDesc(kTargetSizeIndex, MakeListDesc(DT_INT32, kSizesNumCubic));
    targetNode.UpdateOutputDesc(0, yDesc);
    return targetOutput;
}
} // namespace

std::vector<PatternUniqPtr> ResizeDFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for ResizeDFusionPass.");
    std::vector<PatternUniqPtr> patternGraphs;
    auto graphBuilder = es::EsGraphBuilder(kPassName.c_str());
    auto x = graphBuilder.CreateInput(0);
    auto y = es::ResizeD(x, std::vector<int64_t>{1});
    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), kCaptureIdxResizeDNode});
    patternGraphs.emplace_back(std::move(pattern));
    OPS_LOG_D(kPassName.c_str(), "End Patterns for ResizeDFusionPass.");
    return patternGraphs;
}

bool ResizeDFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for ResizeDFusionPass.");
    if (!IsRegbasePlatform()) {
        OPS_LOG_D(kPassName.c_str(), "Only regbase arch need fusion pass.");
        return false;
    }

    NodeIo resizeDIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxResizeDNode, resizeDIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured resize_d node.");
        return false;
    }
    GNode resizeDNode = resizeDIo.node;

    // Mode must be one of linear or cubic, as original MatchModeName.
    const std::string modeName = GetModeName(resizeDNode);
    if (std::find(kSupportedModes.begin(), kSupportedModes.end(), modeName) == kSupportedModes.end()) {
        OPS_LOG_D(kPassName.c_str(), "Mode[%s] is not linear or cubic.", modeName.c_str());
        return false;
    }

    // Data format must exist, as original CheckFusionSupport.
    const std::string dataFormat = GetDataFormat(resizeDNode);
    if (dataFormat.empty()) {
        OPS_LOG_D(kPassName.c_str(), "Cannot get attr data_format.");
        return false;
    }
    if (modeName == "linear") {
        if (dataFormat != "NCHW") {
            OPS_LOG_D(kPassName.c_str(), "Linear mode data_format is only support NCHW.");
            return false;
        }
    } else if ((dataFormat != "NCHW") && (dataFormat != "HWNC")) {
        OPS_LOG_D(kPassName.c_str(), "Cubic mode data_format is only support NCHW or HWNC.");
        return false;
    }

    TensorDesc xDesc;
    if (resizeDNode.GetInputDesc(kResizeDXIndex, xDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get input desc x of resize_d node.");
        return false;
    }
    TensorDesc yDesc;
    if (resizeDNode.GetOutputDesc(0, yDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get output desc of resize_d node.");
        return false;
    }

    const bool supportResult = (modeName == "linear") ? CheckLinearSupport(resizeDNode, xDesc, yDesc) :
                                                        CheckCubicSupport(resizeDNode, xDesc, yDesc);
    if (!supportResult) {
        OPS_LOG_D(kPassName.c_str(), "Check fusion support not success, not fusion.");
        return false;
    }

    OPS_LOG_D(kPassName.c_str(), "End MeetRequirements for ResizeDFusionPass.");
    return true;
}

GraphUniqPtr ResizeDFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for ResizeDFusionPass.");
    NodeIo resizeDIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxResizeDNode, resizeDIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured resize_d node.");
        return nullptr;
    }
    GNode resizeDNode = resizeDIo.node;

    TensorDesc xDesc;
    if (resizeDNode.GetInputDesc(kResizeDXIndex, xDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get input desc x of resize_d node.");
        return nullptr;
    }
    TensorDesc yDesc;
    if (resizeDNode.GetOutputDesc(0, yDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get output desc of resize_d node.");
        return nullptr;
    }

    const std::string modeName = GetModeName(resizeDNode);
    const std::string dataFormat = GetDataFormat(resizeDNode);
    const std::vector<int64_t> sizes = GetSizesAttr(resizeDNode);
    if ((sizes.size() != kSizesNumLinear) && (sizes.size() != kSizesNumCubic)) {
        OPS_LOG_E(kPassName.c_str(), "Invalid sizes attr, fusion failed.");
        return nullptr;
    }

    // Convert coordinate_transformation_mode to align_corners, and get scales attr.
    AscendString ctmName("half_pixel");
    if (resizeDNode.GetAttr("coordinate_transformation_mode", ctmName) != SUCCESS) {
        OPS_LOG_I(kPassName.c_str(), "Get attr coordinate_transformation_mode failed, set to default.");
    }
    const bool alignCorners = (std::string(ctmName.GetString()) == "align_corners");
    const std::vector<float> scales = GetScalesAttr(resizeDNode,
                                                    (modeName == "linear") ? kSizesNumLinear : kSizesNumCubic);

    auto graphBuilder = es::EsGraphBuilder("replacement");
    auto rX = graphBuilder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());

    // Build const size input from attr sizes, dtype must be int32.
    std::vector<int32_t> sizeValues;
    for (const int64_t sizeValue : sizes) {
        sizeValues.push_back(static_cast<int32_t>(sizeValue));
    }
    auto sizeConst = graphBuilder.CreateConst(sizeValues,
                                              std::vector<int64_t>{static_cast<int64_t>(sizeValues.size())});
    UpdateConstOutputDesc(sizeConst, static_cast<int64_t>(sizeValues.size()), DT_INT32);

    es::EsTensorHolder targetOutput;
    if (modeName == "linear") {
        targetOutput = BuildLinearChain(graphBuilder, rX, sizeConst, xDesc, yDesc, alignCorners, scales[0]);
    } else {
        targetOutput = BuildCubicChain(graphBuilder, rX, sizeConst, xDesc, yDesc, dataFormat, alignCorners, scales);
    }

    GraphUniqPtr replaceGraph = graphBuilder.BuildAndReset({targetOutput});
    OPS_LOG_D(kPassName.c_str(), "End Replacement for ResizeDFusionPass.");
    return replaceGraph;
}

REG_FUSION_PASS(ResizeDFusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace ops

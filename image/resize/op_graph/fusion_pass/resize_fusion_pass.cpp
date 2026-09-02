/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "resize_fusion_pass.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/es_graph_builder.h"

#include "common/inc/error_util.h"

using namespace ge;
using namespace fusion;

/**
 * @brief Define fusion resize pattern
 * @details Replace single Resize with target op:
 *
 *  static shape (nearest 4D / linear 4D):
 *        x                              x
 *        |                              |
 *      Resize                 ResizeNearestNeighborV2 / ResizeBilinearV2
 *        |                              |
 *       xxx                            xxx
 *
 *  dynamic shape(onnx) or linear 5D:
 *        x  roi  scales  sizes          x        sizes
 *         \   |    |     /               |          |
 *          \  |    |    /                |        Slice(offsets=[2], size=[2/3])
 *             Resize        ==>          |          |
 *               |                         \        /
 *              xxx                    ResizeNearestNeighborV2 / ResizeBilinearV2
 *                                      / ResizeTrilinear
 *                                         |
 *                                        xxx
 */

namespace ops {
namespace {
const std::string kPassName = "ResizeFusionPass";
constexpr int kCaptureIdxResizeNode = 0;
constexpr int kResizeIrInputNum = 4;
constexpr int kResizeXIndex = 0;
constexpr int kResizeRoiIndex = 1;
constexpr int kResizeScalesIndex = 2;
constexpr int kResizeSizesIndex = 3;
constexpr int kMaxNullOptionalNum = 2;
constexpr int64_t kMinOutputDimNum = 4;
constexpr int64_t kOutputDimNum4D = 4;
constexpr int64_t kOutputDimNum5D = 5;
constexpr int64_t kSliceOffsets = 2;
constexpr int64_t kSizeNum2D = 2;
constexpr int64_t kSizeNum3D = 3;
constexpr int kSliceOffsetsIndex = 1;
constexpr int kSliceSizeIndex = 2;
constexpr int64_t kUnknownDim = -1;
constexpr int64_t kUnknownDimNum = -2;
constexpr int kTargetXIndex = 0;
constexpr int kTargetSizeIndex = 1;
const char* kIrInputNames[kResizeIrInputNum] = {"x", "roi", "scales", "sizes"};
const std::vector<std::string> kSupportedModes = {"nearest", "linear", "cubic"};
const std::vector<Format> kSupportedFormats = {FORMAT_NHWC, FORMAT_NCHW, FORMAT_NCDHW};

bool IsDvppNode(const GNode& resizeNode)
{
    AscendString engineName;
    if ((resizeNode.GetAttr("_specified_engine_name", engineName) == GRAPH_SUCCESS) &&
        (std::string(engineName.GetString()) == "DNN_VM_DVPP")) {
        return true;
    }
    AscendString kernelLibName;
    if ((resizeNode.GetAttr("_specified_kernel_lib_name", kernelLibName) == GRAPH_SUCCESS) &&
        (std::string(kernelLibName.GetString()) == "dvpp_ops_kernel")) {
        return true;
    }
    return false;
}

bool IsOnnxResize(const GNode& resizeNode)
{
    AscendString originalType;
    if (resizeNode.GetAttr("resize_original_type", originalType) != GRAPH_SUCCESS) {
        return false;
    }
    return std::string(originalType.GetString()) == "onnx_resize";
}

bool HasUnknownDim(const std::vector<int64_t>& dims)
{
    return (std::find(dims.begin(), dims.end(), kUnknownDim) != dims.end()) ||
           (std::find(dims.begin(), dims.end(), kUnknownDimNum) != dims.end());
}

bool IsSupportedSpatialFormat(const Format& inputFormat)
{
    return std::find(kSupportedFormats.begin(), kSupportedFormats.end(), inputFormat) != kSupportedFormats.end();
}

std::string GetModeName(const GNode& resizeNode)
{
    // The default value of mode is "nearest" in proto definition.
    AscendString modeName("nearest");
    if (resizeNode.GetAttr("mode", modeName) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Get attr mode failed, use default value nearest.");
    }
    return std::string(modeName.GetString());
}

// Extract spatial size from output dims according to input format, as original ClcOutputSize.
std::vector<int32_t> CalcOutputSize(const Format& inputFormat, const std::vector<int64_t>& dims)
{
    std::vector<int32_t> outputSize;
    if (inputFormat == FORMAT_NHWC) {
        outputSize.push_back(static_cast<int32_t>(dims[1]));
        outputSize.push_back(static_cast<int32_t>(dims[2]));
    } else if (inputFormat == FORMAT_NCHW) {
        outputSize.push_back(static_cast<int32_t>(dims[2]));
        outputSize.push_back(static_cast<int32_t>(dims[3]));
    } else if (inputFormat == FORMAT_NCDHW) {
        outputSize.push_back(static_cast<int32_t>(dims[2]));
        outputSize.push_back(static_cast<int32_t>(dims[3]));
        outputSize.push_back(static_cast<int32_t>(dims[4]));
    }
    return outputSize;
}

void UpdateConstOutputDesc(const es::EsTensorHolder& constTensor, const int64_t elementNum, const DataType& dataType)
{
    TensorDesc constDesc;
    constTensor.GetProducer()->GetOutputDesc(0, constDesc);
    constDesc.SetShape(Shape({elementNum}));
    constDesc.SetOriginShape(Shape({elementNum}));
    constDesc.SetDataType(dataType);
    constDesc.SetFormat(FORMAT_ND);
    constDesc.SetOriginFormat(FORMAT_ND);
    constTensor.GetProducer()->UpdateOutputDesc(0, constDesc);
}

es::EsTensorHolder BuildTargetOp(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& x,
                                 const es::EsTensorHolder& size, const std::string& modeName, const int64_t dimsSize,
                                 const bool alignCorners, const bool halfPixelCenters)
{
    if (modeName == "nearest") {
        return es::ResizeNearestNeighborV2(x, size, alignCorners, halfPixelCenters);
    }
    if (dimsSize == kOutputDimNum4D) {
        return es::ResizeBilinearV2(x, size, alignCorners, halfPixelCenters);
    }
    return es::ResizeTrilinear(x, size, alignCorners, halfPixelCenters);
}
} // namespace

std::vector<PatternUniqPtr> ResizeFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for ResizeFusionPass.");
    std::vector<PatternUniqPtr> patternGraphs;
    // roi and scales are optional inputs, sizes must exist. Cover 4/3/2 actual input number.
    for (int nullOptionalNum = 0; nullOptionalNum <= kMaxNullOptionalNum; ++nullOptionalNum) {
        auto graphBuilder = es::EsGraphBuilder(kPassName.c_str());
        auto resizeInputs = graphBuilder.CreateInputs<kResizeIrInputNum>();
        for (int i = kResizeRoiIndex; i < kResizeRoiIndex + nullOptionalNum; ++i) {
            resizeInputs[i] = nullptr;
        }
        auto y = es::Resize(resizeInputs[kResizeXIndex], resizeInputs[kResizeRoiIndex],
                            resizeInputs[kResizeScalesIndex], resizeInputs[kResizeSizesIndex]);
        auto graph = graphBuilder.BuildAndReset({y});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*y.GetProducer(), kCaptureIdxResizeNode});
        patternGraphs.emplace_back(std::move(pattern));
    }
    OPS_LOG_D(kPassName.c_str(), "End Patterns for ResizeFusionPass.");
    return patternGraphs;
}

bool ResizeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for ResizeFusionPass.");
    NodeIo resizeIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxResizeNode, resizeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured resize node.");
        return false;
    }
    GNode resizeNode = resizeIo.node;

    // Skip nodes which run on dvpp.
    if (IsDvppNode(resizeNode)) {
        OPS_LOG_D(kPassName.c_str(), "Resize node has dvpp attr, no need to change.");
        return false;
    }

    // Mode must be one of nearest/linear/cubic, cubic mode is not supported.
    const std::string modeName = GetModeName(resizeNode);
    if (std::find(kSupportedModes.begin(), kSupportedModes.end(), modeName) == kSupportedModes.end()) {
        OPS_LOG_D(kPassName.c_str(), "Mode[%s] is not nearest or linear or cubic.", modeName.c_str());
        return false;
    }
    if (modeName == "cubic") {
        OPS_LOG_D(kPassName.c_str(), "Cubic mode, no need to change.");
        return false;
    }

    // Output dim must be greater than or equal to 4.
    TensorDesc yDesc;
    if (resizeNode.GetOutputDesc(0, yDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get output desc of resize node.");
        return false;
    }
    const std::vector<int64_t> dims = yDesc.GetShape().GetDims();
    const int64_t dimsSize = static_cast<int64_t>(dims.size());
    if (dimsSize < kMinOutputDimNum) {
        OPS_LOG_D(kPassName.c_str(), "Output dim must >= 4, but got %ld.", dimsSize);
        return false;
    }

    // Dynamic shape is only supported when resize is converted from onnx.
    const bool sizeIsConst = !HasUnknownDim(dims);
    if (!sizeIsConst && !IsOnnxResize(resizeNode)) {
        OPS_LOG_D(kPassName.c_str(), "Dynamic shape and not onnx, no need to change.");
        return false;
    }

    TensorDesc xDesc;
    if (resizeNode.GetInputDesc(kResizeXIndex, xDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get input desc x of resize node.");
        return false;
    }

    // Nearest mode only supports float16 and float32.
    if ((modeName == "nearest") && (xDesc.GetDataType() != DT_FLOAT) && (xDesc.GetDataType() != DT_FLOAT16)) {
        OPS_LOG_D(kPassName.c_str(), "Nearest mode only supports float16 and float32.");
        return false;
    }

    const bool isLinear5D = (modeName == "linear") && (dimsSize == kOutputDimNum5D);
    const bool useSliceBranch = !sizeIsConst || isLinear5D;
    if (useSliceBranch) {
        // Slice branch needs the sizes input.
        TensorDesc sizesDesc;
        if (resizeNode.GetInputDesc(kResizeSizesIndex, sizesDesc) != SUCCESS) {
            OPS_LOG_D(kPassName.c_str(), "Slice branch needs sizes input, no need to change.");
            return false;
        }
    } else if (!IsSupportedSpatialFormat(xDesc.GetFormat())) {
        // Const branch extracts output size from output dims according to input format.
        OPS_LOG_D(kPassName.c_str(), "Format[%d] is not supported to extract output size.", xDesc.GetFormat());
        return false;
    }

    OPS_LOG_D(kPassName.c_str(), "End MeetRequirements for ResizeFusionPass.");
    return true;
}

GraphUniqPtr ResizeFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for ResizeFusionPass.");
    NodeIo resizeIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxResizeNode, resizeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured resize node.");
        return nullptr;
    }
    GNode resizeNode = resizeIo.node;

    // Get source node info.
    TensorDesc xDesc;
    if (resizeNode.GetInputDesc(kResizeXIndex, xDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get input desc x of resize node.");
        return nullptr;
    }
    TensorDesc yDesc;
    if (resizeNode.GetOutputDesc(0, yDesc) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get output desc of resize node.");
        return nullptr;
    }
    const std::vector<int64_t> dims = yDesc.GetShape().GetDims();
    const int64_t dimsSize = static_cast<int64_t>(dims.size());
    const std::string modeName = GetModeName(resizeNode);

    // Convert coordinate_transformation_mode to half_pixel_centers and align_corners.
    AscendString ctmName("half_pixel");
    if (resizeNode.GetAttr("coordinate_transformation_mode", ctmName) != SUCCESS) {
        OPS_LOG_I(kPassName.c_str(), "Get attr coordinate_transformation_mode failed, set to default.");
    }
    const std::string ctmValue(ctmName.GetString());
    const bool halfPixelCenters = (ctmValue == "pytorch_half_pixel");
    const bool alignCorners = (ctmValue == "align_corners");

    const bool sizeIsConst = !HasUnknownDim(dims);
    const bool isLinear5D = (modeName == "linear") && (dimsSize == kOutputDimNum5D);
    const bool useSliceBranch = !sizeIsConst || isLinear5D;

    // Create boundary inputs in IR order to keep consistent with the matched subgraph.
    auto graphBuilder = es::EsGraphBuilder("replacement");
    std::map<int, es::EsTensorHolder> boundaryInputs;
    int boundaryIndex = 0;
    for (int irIndex = 0; irIndex < kResizeIrInputNum; ++irIndex) {
        TensorDesc inputDesc;
        if (resizeNode.GetInputDesc(irIndex, inputDesc) != SUCCESS) {
            continue;
        }
        boundaryInputs[irIndex] = graphBuilder.CreateInput(boundaryIndex++, kIrInputNames[irIndex],
                                                           inputDesc.GetDataType(), inputDesc.GetFormat(),
                                                           inputDesc.GetShape().GetDims());
    }

    // Build target op and consume unused boundary inputs with Identity.
    es::EsTensorHolder targetOutput;
    TensorDesc targetSizeDesc;
    if (useSliceBranch) {
        TensorDesc sizesDesc;
        if (resizeNode.GetInputDesc(kResizeSizesIndex, sizesDesc) != SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Failed to get input desc sizes of resize node.");
            return nullptr;
        }
        const int64_t spatialDimNum = (dimsSize == kOutputDimNum5D) ? kSizeNum3D : kSizeNum2D;
        auto offsetsConst = graphBuilder.CreateConst(std::vector<int64_t>{kSliceOffsets}, std::vector<int64_t>{1});
        UpdateConstOutputDesc(offsetsConst, 1, DT_INT64);
        auto sizeConst = graphBuilder.CreateConst(std::vector<int64_t>{spatialDimNum}, std::vector<int64_t>{1});
        UpdateConstOutputDesc(sizeConst, 1, DT_INT64);
        auto sliceOutput = es::Slice(boundaryInputs[kResizeSizesIndex], offsetsConst, sizeConst);

        GNode sliceNode = *sliceOutput.GetProducer();
        TensorDesc sliceInputDesc = sizesDesc;
        sliceNode.UpdateInputDesc(0, sliceInputDesc);
        TensorDesc sliceOffsetsDesc;
        sliceOffsetsDesc.SetDataType(DT_INT64);
        sliceOffsetsDesc.SetFormat(FORMAT_ND);
        sliceOffsetsDesc.SetOriginFormat(FORMAT_ND);
        sliceOffsetsDesc.SetShape(Shape({1}));
        sliceOffsetsDesc.SetOriginShape(Shape({1}));
        sliceNode.UpdateInputDesc(1, sliceOffsetsDesc);
        sliceNode.UpdateInputDesc(kSliceSizeIndex, sliceOffsetsDesc);
        TensorDesc sliceOutputDesc = sizesDesc;
        sliceOutputDesc.SetShape(Shape({spatialDimNum}));
        sliceOutputDesc.SetOriginShape(Shape({spatialDimNum}));
        sliceNode.UpdateOutputDesc(0, sliceOutputDesc);

        targetOutput = BuildTargetOp(graphBuilder, boundaryInputs[kResizeXIndex], sliceOutput, modeName, dimsSize,
                                     alignCorners, halfPixelCenters);
        targetSizeDesc = sliceOutputDesc;
    } else {
        // Extract spatial size from output dims and build const size input.
        const std::vector<int32_t> outputSize = CalcOutputSize(xDesc.GetFormat(), dims);
        auto sizeConst = graphBuilder.CreateConst(outputSize,
                                                  std::vector<int64_t>{static_cast<int64_t>(outputSize.size())});
        UpdateConstOutputDesc(sizeConst, static_cast<int64_t>(outputSize.size()), DT_INT32);

        targetOutput = BuildTargetOp(graphBuilder, boundaryInputs[kResizeXIndex], sizeConst, modeName, dimsSize,
                                     alignCorners, halfPixelCenters);
        targetSizeDesc.SetDataType(DT_INT32);
        targetSizeDesc.SetFormat(FORMAT_ND);
        targetSizeDesc.SetOriginFormat(FORMAT_ND);
        targetSizeDesc.SetShape(Shape({static_cast<int64_t>(outputSize.size())}));
        targetSizeDesc.SetOriginShape(Shape({static_cast<int64_t>(outputSize.size())}));
    }

    // Consume roi/scales and unused sizes boundary inputs with Identity, which is equal to delete inputs.
    for (int irIndex = kResizeRoiIndex; irIndex < kResizeIrInputNum; ++irIndex) {
        if (boundaryInputs.find(irIndex) == boundaryInputs.end()) {
            continue;
        }
        if (useSliceBranch && (irIndex == kResizeSizesIndex)) {
            continue;
        }
        es::Identity(boundaryInputs[irIndex]);
    }

    // Update target op desc with source desc to keep shape/dtype/format.
    GNode targetNode = *targetOutput.GetProducer();
    targetNode.UpdateInputDesc(kTargetXIndex, xDesc);
    targetNode.UpdateInputDesc(kTargetSizeIndex, targetSizeDesc);
    targetNode.UpdateOutputDesc(0, yDesc);

    GraphUniqPtr replaceGraph = graphBuilder.BuildAndReset({targetOutput});
    OPS_LOG_D(kPassName.c_str(), "End Replacement for ResizeFusionPass.");
    return replaceGraph;
}

REG_FUSION_PASS(ResizeFusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace ops

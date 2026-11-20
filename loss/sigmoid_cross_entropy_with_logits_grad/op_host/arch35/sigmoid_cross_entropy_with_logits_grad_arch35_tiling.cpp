/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_grad_arch35_tiling.cpp
 * \brief
 */
#include "sigmoid_cross_entropy_with_logits_grad_arch35_tiling.h"
#include "register/op_def_registry.h"
#include "log/log.h"
#include "../../op_kernel/arch35/sigmoid_cross_entropy_with_logits_grad_tiling_data.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <limits>
#include <set>

using namespace ge;

namespace optiling {

static constexpr size_t IDX_PREDICT = 0;
static constexpr size_t IDX_TARGET = 1;
static constexpr size_t IDX_DOUT = 2;
static constexpr size_t WORKSPACE_NUM = 1;
static constexpr size_t MAX_DIM_NUM = 8;

static constexpr int64_t kMinBitsPerCore = 32768;
static constexpr int64_t kElemAlign = 512;
static constexpr int64_t kUbAlignBytes = 256;
static constexpr int64_t kBufferNum = 2;

static int64_t CeilDiv(int64_t value, int64_t factor) { return (value + factor - 1) / factor; }

static int64_t AlignDown(int64_t value, int64_t factor) { return value / factor * factor; }

static int64_t AlignUp(int64_t value, int64_t factor) { return (value + factor - 1) / factor * factor; }

static bool ReadPlatformResources(gert::TilingContext* context, int64_t& availableCoreNum, int64_t& platformUbBytes)
{
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    const platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (coreNum == 0 || ubBytes == 0 || coreNum > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        ubBytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    availableCoreNum = static_cast<int64_t>(coreNum);
    platformUbBytes = static_cast<int64_t>(ubBytes);
    return true;
}

static bool ComputeSplit(int64_t totalElements, int64_t dtypeBytes, int64_t availableCoreNum, int64_t platformUbBytes,
                         SigmoidCrossEntropyWithLogitsGradTilingData& td)
{
    if (totalElements <= 0 || dtypeBytes <= 0 || availableCoreNum <= 0 || platformUbBytes <= 0) {
        return false;
    }

    // Multi-core split: keep at least kMinBitsPerCore bits of work per core to amortize launch overhead.
    int64_t minElemsPerCore = std::max<int64_t>(1, kMinBitsPerCore / (dtypeBytes * 8));
    int64_t requestedCoreNum = CeilDiv(totalElements, minElemsPerCore);
    int64_t coreNum = std::max<int64_t>(1, std::min(requestedCoreNum, availableCoreNum));

    int64_t blockFormer = AlignUp(CeilDiv(totalElements, coreNum), kElemAlign);
    int64_t blockNum = CeilDiv(totalElements, blockFormer);

    // UB split: 4 queues x kBufferNum(2) x sizeof(T) + 5 float temp buffers, per element.
    // Reserve a fixed margin for the per-buffer alignment overhead added by TPipe's InitBuffer.
    constexpr int64_t kUbReserveBytes = 16 * 1024;
    int64_t perElemUbBytes = 4 * kBufferNum * dtypeBytes + 5 * static_cast<int64_t>(sizeof(float));
    int64_t ubAvailableBytes = AlignDown(platformUbBytes, kUbAlignBytes) - kUbReserveBytes;
    if (ubAvailableBytes <= 0) {
        return false;
    }
    int64_t alignElems = kUbAlignBytes / dtypeBytes;
    int64_t maxTileElems = ubAvailableBytes / perElemUbBytes;
    int64_t ubFormer = std::min(blockFormer, AlignDown(maxTileElems, alignElems));
    if (ubFormer < alignElems || ubFormer * perElemUbBytes > ubAvailableBytes) {
        return false;
    }

    td.blockNum = static_cast<uint32_t>(blockNum);
    td.blockFormer = static_cast<uint32_t>(blockFormer);
    td.ubFormer = static_cast<uint32_t>(ubFormer);
    return true;
}

static ge::graphStatus TilingForSigmoidCrossEntropyWithLogitsGrad(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto nodeName = context->GetNodeName();
    if (nodeName != nullptr) {
        OP_LOGI(nodeName, "Enter SigmoidCrossEntropyWithLogitsGradTilingFunc");
    }
    auto predictShapePtr = context->GetInputShape(IDX_PREDICT);
    if (predictShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto predictShape = predictShapePtr->GetStorageShape();

    OP_CHECK_IF(predictShape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "predict dim num must be <= 8, got %zu", predictShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    int64_t totalElements = 1;
    for (size_t i = 0; i < predictShape.GetDimNum(); ++i) {
        int64_t dim = predictShape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(nodeName, "predict dim must be non-negative, dim[%zu]=%ld", i, dim),
                    return ge::GRAPH_FAILED);
        if (dim != 0 && totalElements > std::numeric_limits<int64_t>::max() / dim) {
            OP_LOGE(nodeName, "predict total elements overflow int64");
            return ge::GRAPH_FAILED;
        }
        totalElements *= dim;
    }

    auto predictDesc = context->GetInputDesc(IDX_PREDICT);
    if (predictDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType inputDtype = predictDesc->GetDataType();

    const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    OP_CHECK_IF(supportedDtypes.count(inputDtype) == 0,
                OP_LOGE(nodeName, "predict only support FP16/FP32/BF16, got %d", static_cast<int32_t>(inputDtype)),
                return ge::GRAPH_FAILED);

    auto targetDesc = context->GetInputDesc(IDX_TARGET);
    if (targetDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType targetDtype = targetDesc->GetDataType();
    OP_CHECK_IF(supportedDtypes.count(targetDtype) == 0,
                OP_LOGE(nodeName, "target only support FP16/FP32/BF16, got %d", static_cast<int32_t>(targetDtype)),
                return ge::GRAPH_FAILED);

    auto doutDesc = context->GetInputDesc(IDX_DOUT);
    if (doutDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType doutDtype = doutDesc->GetDataType();
    OP_CHECK_IF(supportedDtypes.count(doutDtype) == 0,
                OP_LOGE(nodeName, "dout only support FP16/FP32/BF16, got %d", static_cast<int32_t>(doutDtype)),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(inputDtype != targetDtype,
                OP_LOGE(nodeName, "predict and target dtype must be the same, predict=%d, target=%d",
                        static_cast<int32_t>(inputDtype), static_cast<int32_t>(targetDtype)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputDtype != doutDtype,
                OP_LOGE(nodeName, "predict and dout dtype must be the same, predict=%d, dout=%d",
                        static_cast<int32_t>(inputDtype), static_cast<int32_t>(doutDtype)),
                return ge::GRAPH_FAILED);

    auto targetShapePtr = context->GetInputShape(IDX_TARGET);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShapePtr);
    auto targetShape = targetShapePtr->GetStorageShape();
    OP_CHECK_IF(targetShape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "target dim num must be <= 8, got %zu", targetShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    auto doutShapePtr = context->GetInputShape(IDX_DOUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, doutShapePtr);
    auto doutShape = doutShapePtr->GetStorageShape();
    OP_CHECK_IF(doutShape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "dout dim num must be <= 8, got %zu", doutShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    bool targetShapeEqual = (predictShape.GetDimNum() == targetShape.GetDimNum());
    for (size_t i = 0; i < predictShape.GetDimNum() && targetShapeEqual; ++i) {
        if (predictShape.GetDim(i) != targetShape.GetDim(i)) {
            targetShapeEqual = false;
        }
    }
    OP_CHECK_IF(!targetShapeEqual, OP_LOGE(nodeName, "target shape must be equal to predict shape"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(predictShape.GetShapeSize() != doutShape.GetShapeSize(),
                OP_LOGE(nodeName, "predict and dout shape size must be equal"), return ge::GRAPH_FAILED);

    SigmoidCrossEntropyWithLogitsGradTilingData*
        tilingData = context->GetTilingData<SigmoidCrossEntropyWithLogitsGradTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData->totalLength = static_cast<uint64_t>(totalElements);

    if (totalElements == 0) {
        tilingData->blockNum = 1;
        tilingData->blockFormer = 0;
        tilingData->ubFormer = 1;
        size_t* ws = context->GetWorkspaceSizes(WORKSPACE_NUM);
        if (ws != nullptr) {
            ws[0] = 0;
        }
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    int64_t availableCoreNum = 0;
    int64_t platformUbBytes = 0;
    if (!ReadPlatformResources(context, availableCoreNum, platformUbBytes)) {
        OP_LOGE(nodeName, "failed to read platform resources");
        return ge::GRAPH_FAILED;
    }

    int64_t dtypeBytes = (inputDtype == ge::DT_FLOAT) ? 4 : 2;
    if (!ComputeSplit(totalElements, dtypeBytes, availableCoreNum, platformUbBytes, *tilingData)) {
        OP_LOGE(nodeName, "failed to compute tiling split");
        return ge::GRAPH_FAILED;
    }

    size_t* ws = context->GetWorkspaceSizes(WORKSPACE_NUM);
    if (ws != nullptr) {
        ws[0] = 0;
    }
    context->SetBlockDim(tilingData->blockNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseForSigmoidCrossEntropyWithLogitsGrad(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsGrad)
    .Tiling(TilingForSigmoidCrossEntropyWithLogitsGrad)
    .TilingParse<SigmoidCrossEntropyWithLogitsGradCompileInfo>(ParseForSigmoidCrossEntropyWithLogitsGrad);

} // namespace optiling

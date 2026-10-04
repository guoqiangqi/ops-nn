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
 * \file gemv_sigmoid_tiling.cpp
 * \brief
 */

#include "gemv_sigmoid_tiling.h"

#include <algorithm>
#include <limits>
#include "gemv_sigmoid_tiling_key.h"
#include "securec.h"
#include "error_util.h"

namespace optiling {
namespace {
constexpr size_t X_INPUT_INDEX = 0;
constexpr size_t WEIGHT_INPUT_INDEX = 1;
constexpr size_t OUT_OUTPUT_INDEX = 0;
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr size_t VECTOR_DIM_NUM = 1;
constexpr size_t N_DIM_INDEX = 0;
constexpr size_t K_DIM_INDEX = 1;
constexpr int64_t MAX_DIM_SIZE = std::numeric_limits<uint32_t>::max();
constexpr uint32_t AIV_AIC_RATIO = 2;
constexpr uint64_t ALIGN_SIZE = 16;
constexpr uint64_t BF16_BYTES = 2;
constexpr uint64_t FP32_BYTES = 4;
// Two physical input rows and one output row per ping-pong UB slot.
constexpr uint64_t UB_BUFFER_ROWS = 6;

} // namespace

void InitGemvSigmoidCompileInfo(fe::PlatFormInfos* platformInfo, GemvSigmoidCompileInfo& compileInfo)
{
    platform_ascendc::PlatformAscendC platform(platformInfo);
    compileInfo.socVersion = platform.GetSocVersion();
    compileInfo.aicNum = platform.GetCoreNumAic();
    compileInfo.aivNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo.l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo.ubSize);
}

bool GemvSigmoidTiling::IsCapable() { return true; }

ge::graphStatus GemvSigmoidTiling::GetPlatformInfo()
{
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        InitGemvSigmoidCompileInfo(platformInfo, compileInfo_);
    } else {
        const auto* compileInfo = context_->GetCompileInfo<GemvSigmoidCompileInfo>();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
        compileInfo_ = *compileInfo;
    }
    OP_CHECK_IF(compileInfo_.socVersion != platform_ascendc::SocVersion::ASCEND950 &&
                    compileInfo_.socVersion != platform_ascendc::SocVersion::ASCEND350,
                OP_LOGE(context_, "GemvSigmoid only supports Ascend950 and Ascend350 (arch35)."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(compileInfo_.aicNum == 0 || compileInfo_.aivNum != AIV_AIC_RATIO * compileInfo_.aicNum,
                OP_LOGE(context_, "GemvSigmoid requires MIX 1 AIC : 2 AIV."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemvSigmoidTiling::CheckDtypeAndFormat() const
{
    const auto* xDesc = context_->GetInputDesc(X_INPUT_INDEX);
    const auto* weightDesc = context_->GetInputDesc(WEIGHT_INPUT_INDEX);
    const auto* outDesc = context_->GetOutputDesc(OUT_OUTPUT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, weightDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outDesc);
    OP_CHECK_IF(xDesc->GetDataType() != ge::DT_BF16 || weightDesc->GetDataType() != ge::DT_BF16 ||
                    outDesc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE(context_, "Only BF16 inputs and FLOAT32 output are supported."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(xDesc->GetStorageFormat() != ge::FORMAT_ND || weightDesc->GetStorageFormat() != ge::FORMAT_ND ||
                    outDesc->GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE(context_, "Only ND format is supported."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemvSigmoidTiling::GetShapeAttrsInfo()
{
    auto ret = CheckDtypeAndFormat();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    const auto* xShape = context_->GetInputShape(X_INPUT_INDEX);
    const auto* weightShape = context_->GetInputShape(WEIGHT_INPUT_INDEX);
    const auto* outShape = context_->GetOutputShape(OUT_OUTPUT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, weightShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outShape);
    const auto& xStorageShape = xShape->GetStorageShape();
    const auto& weightStorageShape = weightShape->GetStorageShape();
    const auto& outStorageShape = outShape->GetStorageShape();
    OP_CHECK_IF(xStorageShape.GetDimNum() != MATRIX_DIM_NUM || weightStorageShape.GetDimNum() != VECTOR_DIM_NUM ||
                    outStorageShape.GetDimNum() != VECTOR_DIM_NUM,
                OP_LOGE(context_, "Expected x [N, K], weight [K], out [N]."), return ge::GRAPH_FAILED);
    const int64_t n = xStorageShape.GetDim(N_DIM_INDEX);
    const int64_t k = xStorageShape.GetDim(K_DIM_INDEX);
    OP_CHECK_IF(n < 0 || k < 0 || n > MAX_DIM_SIZE || k > MAX_DIM_SIZE || weightStorageShape.GetDim(0) != k ||
                    outStorageShape.GetDim(0) != n,
                OP_LOGE(context_, "Invalid shapes or dimensions exceeding uint32 range."), return ge::GRAPH_FAILED);
    tilingData_.n = static_cast<uint32_t>(n);
    tilingData_.k = static_cast<uint32_t>(k);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemvSigmoidTiling::DoOpTiling()
{
    const uint64_t tileNum = (static_cast<uint64_t>(tilingData_.n) + tilingData_.baseN - 1) / tilingData_.baseN;
    tilingData_.usedCoreNum = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(tileNum, compileInfo_.aicNum)));
    if (tilingData_.n == 0 || tilingData_.k == 0) {
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t alignedK = (static_cast<uint64_t>(tilingData_.k) + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
    const uint64_t aBytes = alignedK * BF16_BYTES;
    const uint64_t bBytes = static_cast<uint64_t>(tilingData_.kL1) * tilingData_.baseN * BF16_BYTES;
    const uint64_t ubBytes = UB_BUFFER_ROWS * static_cast<uint64_t>(tilingData_.baseN) * FP32_BYTES;
    OP_CHECK_IF(aBytes + tilingData_.l1Stages * bBytes > compileInfo_.l1Size || ubBytes > compileInfo_.ubSize,
                OP_LOGE(context_, "Weight full load or staging buffers exceed on-chip memory."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemvSigmoidTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t GemvSigmoidTiling::GetTilingKey() const { return GemvSigmoidTilingKey().GetTilingKey(); }

ge::graphStatus GemvSigmoidTiling::GetWorkspaceSize()
{
    // GEMV accumulators pass directly from L0C to UB.
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemvSigmoidTiling::PostTiling()
{
    auto* rawTilingData = context_->GetRawTilingData();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < sizeof(tilingData_),
                OP_LOGE(context_, "Insufficient tiling data capacity."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK,
        OP_LOGE(context_, "Failed to copy tiling data."), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tilingData_));
    context_->SetBlockDim(tilingData_.usedCoreNum);
    auto* workspaceSizes = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    workspaceSizes[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

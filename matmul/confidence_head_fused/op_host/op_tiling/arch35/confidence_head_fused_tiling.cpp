/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "confidence_head_fused_tiling.h"
#include <algorithm>
#include <limits>
#include "securec.h"
#include "confidence_head_fused_tiling_key.h"
#include "error_util.h"

namespace optiling::confidence_head_fused {
namespace {
constexpr size_t HIDDEN_INDEX = 0;
constexpr size_t WEIGHT_INDEX = 1;
constexpr size_t MARKOV_INDEX = 2;
constexpr size_t TEMPERATURE_INDEX = 3;
constexpr size_t CLAMP_LOW_INDEX = 4;
constexpr size_t CLAMP_HIGH_INDEX = 5;
constexpr uint64_t CUBE_ALIGN = 16;
constexpr uint32_t BASE_N = 128;
constexpr uint32_t BASE_K = 128;
constexpr uint32_t K_L1 = 256;
constexpr uint32_t L1_STAGES = 4;
constexpr uint64_t BF16_SIZE = 2;
constexpr uint64_t FLOAT_SIZE = 4;
constexpr uint64_t DOUBLE_BUFFER = 2;
constexpr uint64_t MAX_DIM = std::numeric_limits<uint32_t>::max();

uint64_t AlignK(uint64_t k) { return (k + CUBE_ALIGN - 1) / CUBE_ALIGN * CUBE_ALIGN; }
} // namespace

bool ConfidenceHeadFusedTiling::IsCapable()
{
    return platformInfo_.aicNum != 0 && platformInfo_.aivNum == DOUBLE_BUFFER * platformInfo_.aicNum;
}

ge::graphStatus ConfidenceHeadFusedTiling::GetPlatformInfo()
{
    auto platform = context_->GetPlatformInfo();
    if (platform != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platform);
        GetConfidenceHeadFusedPlatformInfo(ascendcPlatform, platformInfo_);
    } else {
        auto compileInfo = context_->GetCompileInfo<ConfidenceHeadFusedCompileInfo>();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
        platformInfo_ = *compileInfo;
    }
    OP_TILING_CHECK(platformInfo_.socVersion != platform_ascendc::SocVersion::ASCEND950 &&
                        platformInfo_.socVersion != platform_ascendc::SocVersion::ASCEND350,
                    OP_LOGE(context_->GetNodeName(), "ConfidenceHeadFused only supports Ascend950 and Ascend350."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(platformInfo_.aicNum == 0 || platformInfo_.aivNum != DOUBLE_BUFFER * platformInfo_.aicNum,
                    OP_LOGE(context_->GetNodeName(), "ConfidenceHeadFused requires an AIC:AIV ratio of 1:2."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConfidenceHeadFusedTiling::CheckInput(size_t index, ge::DataType dtype, size_t rank, bool optional)
{
    auto desc = optional ? context_->GetOptionalInputDesc(index) : context_->GetInputDesc(index);
    auto shape = optional ? context_->GetOptionalInputShape(index) : context_->GetInputShape(index);
    if (optional && desc == nullptr && shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    OPS_CHECK_NULL_WITH_CONTEXT(context_, desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, shape);
    const auto& originShape = shape->GetOriginShape();
    OP_TILING_CHECK(desc->GetDataType() != dtype || ge::GetPrimaryFormat(desc->GetStorageFormat()) != ge::FORMAT_ND ||
                        originShape.GetDimNum() != rank,
                    OP_LOGE(context_->GetNodeName(), "Input %zu has an invalid dtype, format or rank.", index),
                    return ge::GRAPH_FAILED);
    for (size_t i = 0; i < rank; ++i) {
        auto dim = originShape.GetDim(i);
        OP_TILING_CHECK(dim < 0 || static_cast<uint64_t>(dim) > MAX_DIM,
                        OP_LOGE(context_->GetNodeName(), "Input dimensions must be in [0, UINT32_MAX]."),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConfidenceHeadFusedTiling::GetShapeAttrsInfo()
{
    if (CheckInput(HIDDEN_INDEX, ge::DT_BF16, 2, false) != ge::GRAPH_SUCCESS ||
        CheckInput(WEIGHT_INDEX, ge::DT_BF16, 1, false) != ge::GRAPH_SUCCESS ||
        CheckInput(MARKOV_INDEX, ge::DT_BF16, 2, true) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    for (size_t index = TEMPERATURE_INDEX; index <= CLAMP_HIGH_INDEX; ++index) {
        if (CheckInput(index, ge::DT_FLOAT, 1, true) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        auto shape = context_->GetOptionalInputShape(index);
        OP_TILING_CHECK(shape != nullptr && shape->GetOriginShape().GetDim(0) != 1,
                        OP_LOGE(context_->GetNodeName(), "temperature and clamp inputs must have shape [1]."),
                        return ge::GRAPH_FAILED);
    }
    auto& params = tilingData_.params;
    const auto& hidden = context_->GetInputShape(HIDDEN_INDEX)->GetOriginShape();
    const auto& weight = context_->GetInputShape(WEIGHT_INDEX)->GetOriginShape();
    params.n = static_cast<uint32_t>(hidden.GetDim(0));
    params.kEmbed = static_cast<uint32_t>(hidden.GetDim(1));
    auto markov = context_->GetOptionalInputShape(MARKOV_INDEX);
    params.hasMarkov = markov != nullptr;
    params.kMarkov = markov == nullptr ? 0 : static_cast<uint32_t>(markov->GetOriginShape().GetDim(1));
    OP_TILING_CHECK(markov != nullptr && markov->GetOriginShape().GetDim(0) != hidden.GetDim(0),
                    OP_LOGE(context_->GetNodeName(), "hidden and markov_emb batch sizes differ."),
                    return ge::GRAPH_FAILED);
    uint64_t k = static_cast<uint64_t>(params.kEmbed) + params.kMarkov;
    OP_TILING_CHECK(k > MAX_DIM || static_cast<uint64_t>(weight.GetDim(0)) != k,
                    OP_LOGE(context_->GetNodeName(), "weight length must equal K1+K2 and fit UINT32."),
                    return ge::GRAPH_FAILED);
    params.hasLowLimit = context_->GetOptionalInputShape(CLAMP_LOW_INDEX) != nullptr;
    params.hasHighLimit = context_->GetOptionalInputShape(CLAMP_HIGH_INDEX) != nullptr;
    auto outDesc = context_->GetOutputDesc(0);
    auto outShape = context_->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outShape);
    const auto& out = outShape->GetOriginShape();
    OP_TILING_CHECK(
        outDesc->GetDataType() != ge::DT_FLOAT || ge::GetPrimaryFormat(outDesc->GetStorageFormat()) != ge::FORMAT_ND ||
            out.GetDimNum() != 1 || out.GetDim(0) != hidden.GetDim(0),
        OP_LOGE(context_->GetNodeName(), "Output must be FP32 ND with shape [N]."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConfidenceHeadFusedTiling::DoOpTiling()
{
    auto& params = tilingData_.params;
    auto& cube = tilingData_.cubeTiling;
    cube.baseN = BASE_N;
    cube.baseK = BASE_K;
    cube.kL1 = K_L1;
    cube.l1BufferNum = L1_STAGES;
    uint64_t tiles = (static_cast<uint64_t>(params.n) + BASE_N - 1) / BASE_N;
    params.usedCoreNum = static_cast<uint32_t>(std::max<uint64_t>(1, std::min(tiles, platformInfo_.aicNum)));
    // Each UB slot holds two physical accumulator rows and one logical output row.
    constexpr uint64_t ubBytes = DOUBLE_BUFFER * (DOUBLE_BUFFER + 1) * BASE_N * FLOAT_SIZE;
    OP_TILING_CHECK(platformInfo_.ubSize < ubBytes,
                    OP_LOGE(context_->GetNodeName(), "UB is insufficient for ConfidenceHeadFused."),
                    return ge::GRAPH_FAILED);
    if (params.n != 0 && (params.kEmbed != 0 || params.kMarkov != 0)) {
        uint64_t weightBytes = (AlignK(params.kEmbed) + AlignK(params.kMarkov)) * BF16_SIZE;
        uint64_t featureBytes = static_cast<uint64_t>(K_L1) * BASE_N * BF16_SIZE * L1_STAGES;
        OP_TILING_CHECK(weightBytes + featureBytes >= platformInfo_.l1Size ||
                            DOUBLE_BUFFER * CUBE_ALIGN * BASE_K * BF16_SIZE > platformInfo_.l0aSize ||
                            DOUBLE_BUFFER * BASE_K * BASE_N * BF16_SIZE > platformInfo_.l0bSize ||
                            DOUBLE_BUFFER * CUBE_ALIGN * BASE_N * FLOAT_SIZE > platformInfo_.l0cSize,
                        OP_LOGE(context_->GetNodeName(), "The full-load GEMV tile exceeds on-chip memory capacity."),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConfidenceHeadFusedTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t ConfidenceHeadFusedTiling::GetTilingKey() const { return ConfidenceHeadFusedTilingKey().GetTilingKey(); }

ge::graphStatus ConfidenceHeadFusedTiling::GetWorkspaceSize()
{
    auto workspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    // The accumulator is passed directly through UB; no GM intermediate is required.
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConfidenceHeadFusedTiling::PostTiling()
{
    auto raw = context_->GetRawTilingData();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, raw);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, raw->GetData());
    static_assert(sizeof(CHF::ConfidenceHeadFusedTilingData) % sizeof(uint64_t) == 0);
    OP_TILING_CHECK(memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK,
                    OP_LOGE(context_->GetNodeName(), "Failed to copy ConfidenceHeadFused tiling data."),
                    return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData_));
    context_->SetBlockDim(tilingData_.params.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling::confidence_head_fused

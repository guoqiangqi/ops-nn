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
constexpr size_t BIAS_INDEX = 4;
constexpr size_t CLAMP_LOW_ATTR = 0;
constexpr size_t CLAMP_HIGH_ATTR = 1;
constexpr uint64_t CUBE_ALIGN = 16;
constexpr uint32_t BASE_N = 128;
constexpr uint32_t BASE_K = 128;
constexpr uint32_t K_L1 = 256;
constexpr uint32_t L1_STAGES = 4;
constexpr uint64_t INPUT_ELEMENT_SIZE = 2;
constexpr uint64_t FLOAT_SIZE = 4;
constexpr uint64_t DOUBLE_BUFFER = 2;
constexpr uint64_t MAX_DIM = std::numeric_limits<uint32_t>::max();
constexpr float CLAMP_LIMIT = static_cast<float>(std::numeric_limits<int32_t>::max());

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
    auto hiddenShape = context_->GetInputShape(HIDDEN_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, hiddenShape);
    const auto& hidden = hiddenShape->GetOriginShape();
    size_t rank = hidden.GetDimNum();
    OP_TILING_CHECK(rank != 2 && rank != 3, OP_LOGE(context_->GetNodeName(), "hidden must have rank 2 or 3."),
                    return ge::GRAPH_FAILED);
    auto hiddenDesc = context_->GetInputDesc(HIDDEN_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, hiddenDesc);
    auto inputDtype = hiddenDesc->GetDataType();
    OP_TILING_CHECK(inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_BF16,
                    OP_LOGE(context_->GetNodeName(), "hidden must be FP16 or BF16."), return ge::GRAPH_FAILED);
    if (CheckInput(HIDDEN_INDEX, inputDtype, rank, false) != ge::GRAPH_SUCCESS ||
        CheckInput(WEIGHT_INDEX, inputDtype, 1, false) != ge::GRAPH_SUCCESS ||
        CheckInput(MARKOV_INDEX, inputDtype, rank, true) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckInput(TEMPERATURE_INDEX, ge::DT_FLOAT, 1, true) != ge::GRAPH_SUCCESS ||
        CheckInput(BIAS_INDEX, ge::DT_FLOAT, 1, true) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto temperatureShape = context_->GetOptionalInputShape(TEMPERATURE_INDEX);
    OP_TILING_CHECK(temperatureShape != nullptr && temperatureShape->GetOriginShape().GetDim(0) != 1,
                    OP_LOGE(context_->GetNodeName(), "temperature must have shape [1]."), return ge::GRAPH_FAILED);
    auto biasShape = context_->GetOptionalInputShape(BIAS_INDEX);
    OP_TILING_CHECK(biasShape != nullptr && biasShape->GetOriginShape().GetDim(0) != hidden.GetDim(rank - 2),
                    OP_LOGE(context_->GetNodeName(), "bias must have shape [N], shared across batches."),
                    return ge::GRAPH_FAILED);
    if (context_->GetOptionalInputShape(TEMPERATURE_INDEX) != nullptr) {
        // ValueDepend and TilingInputsDataDependency arrange host staging and value-aware tiling.
        auto temperatureTensor = context_->GetOptionalInputTensor(TEMPERATURE_INDEX);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, temperatureTensor);
        auto temperature = temperatureTensor->GetData<float>();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, temperature);
        OP_TILING_CHECK(*temperature == 0.0f, OP_LOGE(context_->GetNodeName(), "temperature must be nonzero."),
                        return ge::GRAPH_FAILED);
    }
    auto& params = tilingData_.params;
    const auto& weight = context_->GetInputShape(WEIGHT_INDEX)->GetOriginShape();
    auto markov = context_->GetOptionalInputShape(MARKOV_INDEX);
    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        uint64_t dim = static_cast<uint64_t>(hidden.GetDim(i));
        OP_TILING_CHECK(
            (dim != 0 && rows > MAX_DIM / dim) ||
                (markov != nullptr && markov->GetOriginShape().GetDim(i) != hidden.GetDim(i)),
            OP_LOGE(context_->GetNodeName(), "Leading dimensions must match and flattened rows must fit UINT32."),
            return ge::GRAPH_FAILED);
        rows *= dim;
    }
    params.n = static_cast<uint32_t>(rows);
    params.kEmbed = static_cast<uint32_t>(hidden.GetDim(rank - 1));
    params.hasMarkov = markov != nullptr;
    params.kMarkov = markov == nullptr ? 0 : static_cast<uint32_t>(markov->GetOriginShape().GetDim(rank - 1));
    uint64_t k = static_cast<uint64_t>(params.kEmbed) + params.kMarkov;
    OP_TILING_CHECK(k > MAX_DIM || static_cast<uint64_t>(weight.GetDim(0)) != k,
                    OP_LOGE(context_->GetNodeName(), "weight length must equal K1+K2 and fit UINT32."),
                    return ge::GRAPH_FAILED);
    params.hasBias = biasShape != nullptr;
    params.biasN = static_cast<uint32_t>(hidden.GetDim(rank - 2));
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto low = attrs->GetFloat(CLAMP_LOW_ATTR);
    auto high = attrs->GetFloat(CLAMP_HIGH_ATTR);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, low);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, high);
    params.lowLimit = *low;
    params.highLimit = *high;
    // Reserved default bounds disable the corresponding clamp operation.
    params.hasLowLimit = *low != -CLAMP_LIMIT;
    params.hasHighLimit = *high != CLAMP_LIMIT;
    auto outDesc = context_->GetOutputDesc(0);
    auto outShape = context_->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outShape);
    const auto& out = outShape->GetOriginShape();
    OP_TILING_CHECK(outDesc->GetDataType() != ge::DT_FLOAT ||
                        ge::GetPrimaryFormat(outDesc->GetStorageFormat()) != ge::FORMAT_ND ||
                        out.GetDimNum() != rank - 1,
                    OP_LOGE(context_->GetNodeName(), "Output must be FP32 ND with hidden's leading dimensions."),
                    return ge::GRAPH_FAILED);
    for (size_t i = 0; i + 1 < rank; ++i) {
        OP_TILING_CHECK(out.GetDim(i) != hidden.GetDim(i),
                        OP_LOGE(context_->GetNodeName(), "Output shape must be [N] or [B,N]."),
                        return ge::GRAPH_FAILED);
    }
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
    if (params.hasBias != 0 && params.biasN != 0) {
        // Bias[N] repeats per batch; no tile may cross its broadcast boundary.
        tiles = (static_cast<uint64_t>(params.n) / params.biasN) *
                ((static_cast<uint64_t>(params.biasN) + BASE_N - 1) / BASE_N);
    }
    params.usedCoreNum = static_cast<uint32_t>(std::max<uint64_t>(1, std::min(tiles, platformInfo_.aicNum)));
    // Each UB slot holds two accumulator rows, one output row and one FP32 bias row.
    constexpr uint64_t ubBytes = DOUBLE_BUFFER * (DOUBLE_BUFFER + 2) * BASE_N * FLOAT_SIZE;
    OP_TILING_CHECK(platformInfo_.ubSize < ubBytes,
                    OP_LOGE(context_->GetNodeName(), "UB is insufficient for ConfidenceHeadFused."),
                    return ge::GRAPH_FAILED);
    if (params.n != 0 && (params.kEmbed != 0 || params.kMarkov != 0)) {
        uint64_t weightBytes = (AlignK(params.kEmbed) + AlignK(params.kMarkov)) * INPUT_ELEMENT_SIZE;
        uint64_t featureBytes = static_cast<uint64_t>(K_L1) * BASE_N * INPUT_ELEMENT_SIZE * L1_STAGES;
        OP_TILING_CHECK(weightBytes + featureBytes >= platformInfo_.l1Size ||
                            DOUBLE_BUFFER * CUBE_ALIGN * BASE_K * INPUT_ELEMENT_SIZE > platformInfo_.l0aSize ||
                            DOUBLE_BUFFER * BASE_K * BASE_N * INPUT_ELEMENT_SIZE > platformInfo_.l0bSize ||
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

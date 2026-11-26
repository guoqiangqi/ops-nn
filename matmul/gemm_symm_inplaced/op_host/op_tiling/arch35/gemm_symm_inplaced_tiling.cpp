/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_symm_inplaced_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "gemm_symm_inplaced_tiling_key.h"
#include "error_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace {
static constexpr uint32_t INDEX_A = 0;
static constexpr uint32_t INDEX_B = 1;
static constexpr uint32_t INDEX_C = 2;
static constexpr uint32_t INDEX_ATTR_ALPHA = 0;
static constexpr uint32_t INDEX_ATTR_BETA = 1;
static constexpr uint32_t INDEX_ATTR_SIDE = 2;
static constexpr uint32_t INDEX_ATTR_FILL_MODE = 3;
static constexpr uint32_t INDEX_ATTR_TRANSPOSE_X1 = 4;
static constexpr uint32_t INDEX_ATTR_TRANSPOSE_X2 = 5;
static constexpr uint64_t NUM_TWO = 2UL;
static constexpr uint64_t INT32_MAX_LIMIT = static_cast<uint64_t>(INT32_MAX);
static constexpr size_t MIN_SHAPE_DIM = 2;
static constexpr size_t MAX_SHAPE_DIM = 6;
static constexpr uint64_t SYMM_BLOCK_ALIGN_16 = 16UL;
static const char* SIDE_LEFT = "left";
static const char* FILL_MODE_UP = "up";
static const char* FILL_MODE_LOW = "low";
} // namespace

namespace optiling {
namespace gemm_symm_inplaced {

// ====== Extract phases ======

ge::graphStatus GemmSymmInplacedTiling::ExtractAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "attrs is null"),
                    return ge::GRAPH_FAILED);

    const auto* alpha = attrs->GetAttrPointer<float>(INDEX_ATTR_ALPHA);
    alpha_ = (alpha != nullptr) ? *alpha : 1.0F;
    const auto* beta = attrs->GetAttrPointer<float>(INDEX_ATTR_BETA);
    beta_ = (beta != nullptr) ? *beta : 1.0F;

    const char* side = attrs->GetAttrPointer<char>(INDEX_ATTR_SIDE);
    side_ = (side != nullptr) ? std::string(side) : std::string(SIDE_LEFT);

    const char* fillMode = attrs->GetAttrPointer<char>(INDEX_ATTR_FILL_MODE);
    fillMode_ = (fillMode != nullptr) ? std::string(fillMode) : std::string(FILL_MODE_UP);

    const bool* transX1 = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANSPOSE_X1);
    transX1_ = (transX1 != nullptr) ? *transX1 : false;
    const bool* transX2 = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANSPOSE_X2);
    transX2_ = (transX2 != nullptr) ? *transX2 : false;

    aType_ = context_->GetInputDesc(INDEX_A)->GetDataType();
    dtypeSize_ = ge::GetSizeByDataType(aType_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplacedTiling::ExtractShape()
{
    const gert::Shape& aShape = context_->GetInputShape(INDEX_A)->GetOriginShape();
    const gert::Shape& bShape = context_->GetInputShape(INDEX_B)->GetOriginShape();
    const gert::Shape& cShape = context_->GetInputShape(INDEX_C)->GetOriginShape();
    const size_t aDimNum = aShape.GetDimNum();
    const size_t bDimNum = bShape.GetDimNum();
    const size_t cDimNum = cShape.GetDimNum();
    OP_TILING_CHECK(aDimNum < MIN_SHAPE_DIM || aDimNum > MAX_SHAPE_DIM || aDimNum != bDimNum || aDimNum != cDimNum,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "the shape dims of a, b and c must be the same and within the range [2, 6], "
                                          "got a %zuD, b %zuD, c %zuD",
                                          aDimNum, bDimNum, cDimNum),
                    return ge::GRAPH_FAILED);
    // side = "left": a is [..., m, m] (symmetric), b is [..., m, n], c is the
    // in-place [..., m, n].
    m_ = static_cast<uint64_t>(aShape[aDimNum - NUM_TWO]);
    n_ = static_cast<uint64_t>(bShape[bDimNum - 1]);
    batch_ = 1UL;
    for (size_t i = 0; i + NUM_TWO < aDimNum; ++i) {
        batch_ *= static_cast<uint64_t>(aShape[i]);
    }
    return ge::GRAPH_SUCCESS;
}

// ====== Validate phases ======

ge::graphStatus GemmSymmInplacedTiling::ValidateDtype() const
{
    ge::DataType bType = context_->GetInputDesc(INDEX_B)->GetDataType();
    ge::DataType cType = context_->GetInputDesc(INDEX_C)->GetDataType();
    ge::DataType outType = context_->GetOutputDesc(0)->GetDataType();
    OP_TILING_CHECK(
        (aType_ != ge::DT_FLOAT16 && aType_ != ge::DT_BF16) || bType != aType_ || cType != aType_ || outType != aType_,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "a, b and c must use the same dtype, either FLOAT16 or BF16, got a=%d, b=%d, c=%d, "
                              "out=%d",
                              static_cast<int32_t>(aType_), static_cast<int32_t>(bType), static_cast<int32_t>(cType),
                              static_cast<int32_t>(outType)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplacedTiling::ValidateFormat() const
{
    auto aFormat = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_A)->GetStorageFormat());
    auto bFormat = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_B)->GetStorageFormat());
    auto cFormat = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_C)->GetStorageFormat());
    auto outFormat = ge::GetPrimaryFormat(context_->GetOutputDesc(0)->GetStorageFormat());
    OP_TILING_CHECK(
        aFormat != ge::FORMAT_ND || bFormat != ge::FORMAT_ND || cFormat != ge::FORMAT_ND || outFormat != ge::FORMAT_ND,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "a, b and c only support ND format, got a=%d, b=%d, c=%d, out=%d",
                              static_cast<int32_t>(aFormat), static_cast<int32_t>(bFormat),
                              static_cast<int32_t>(cFormat), static_cast<int32_t>(outFormat)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplacedTiling::ValidateShape() const
{
    const gert::Shape& aShape = context_->GetInputShape(INDEX_A)->GetOriginShape();
    const gert::Shape& bShape = context_->GetInputShape(INDEX_B)->GetOriginShape();
    const gert::Shape& cShape = context_->GetInputShape(INDEX_C)->GetOriginShape();
    const size_t aDimNum = aShape.GetDimNum();
    // a must be the square [..., m, m]; b and c must be [..., m, n] with the
    // batch axes matching a (in-place update does not support broadcast).
    OP_TILING_CHECK(
        static_cast<uint64_t>(aShape[aDimNum - 1]) != m_,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "a must be the square matrix [..., m, m], got m=%lu", m_),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(static_cast<uint64_t>(bShape[aDimNum - NUM_TWO]) != m_ ||
                        static_cast<uint64_t>(cShape[aDimNum - NUM_TWO]) != m_ ||
                        static_cast<uint64_t>(cShape[aDimNum - 1]) != n_,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "b and c must be [..., m, n] consistent with a, got m=%lu, n=%lu", m_, n_),
                    return ge::GRAPH_FAILED);
    for (size_t i = 0; i + NUM_TWO < aDimNum; ++i) {
        OP_TILING_CHECK(aShape.GetDim(i) != bShape.GetDim(i) || aShape.GetDim(i) != cShape.GetDim(i),
                        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                              "the batch-axis of a, b and c must be the same, in-place update does "
                                              "not support broadcast"),
                        return ge::GRAPH_FAILED);
    }
    auto isValidDimValue = [](uint64_t dim) -> bool { return dim <= INT32_MAX_LIMIT; };
    OP_TILING_CHECK(!isValidDimValue(m_) || !isValidDimValue(n_) || !isValidDimValue(batch_),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "m, n and the product of the batch axes must be within the range "
                                          "[0, INT32_MAX], got m=%lu, n=%lu, batch=%lu",
                                          m_, n_, batch_),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplacedTiling::ValidateAttrs() const
{
    // side: only the cublas symm side = 'L' composition (A_sym @ B) is
    // implemented; side = 'R' (B @ A_sym) is reserved.
    OP_TILING_CHECK(side_ != SIDE_LEFT,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "side only supports \"left\" currently, \"right\" is not implemented, got %s",
                                          side_.c_str()),
                    return ge::GRAPH_FAILED);
    // fill_mode: which triangle of a carries the valid data (cublas uplo).
    OP_TILING_CHECK(fillMode_ != FILL_MODE_UP && fillMode_ != FILL_MODE_LOW,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "fill_mode must be one of \"up\"/\"low\", got %s",
                                          fillMode_.c_str()),
                    return ge::GRAPH_FAILED);
    // transpose_x1/transpose_x2 are interface placeholders for this iteration
    // (cublas symm has no transpose); non-default true is rejected.
    OP_TILING_CHECK(transX1_ || transX2_,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "transpose_x1/transpose_x2 are not supported yet, both must be false"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ====== GetShapeAttrsInfo: orchestrates extract + validate phases ======

ge::graphStatus GemmSymmInplacedTiling::GetShapeAttrsInfo()
{
    if (ExtractAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ExtractShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateFormat() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ====== Tiling phases ======

uint64_t GemmSymmInplacedTiling::SelectSymmBlock() const
{
    // Hardware caps for the symmetric square block:
    //   - L0C: block^2 * sizeof(float) <= L0C / 2 (single fp32 accumulator slot);
    //   - L1: one double-buffer stage holds A + B = 2 * block^2 * dtype,
    //     each stage region is an L1 half;
    //   - L0A/L0B: block^2 * dtype <= L0A / 2 (ping-pong halves).
    const uint64_t l0cCap = l0cSize_ / NUM_TWO / sizeof(float);
    const uint64_t l1Cap = l1Size_ / NUM_TWO / (NUM_TWO * dtypeSize_);
    const uint64_t l0Cap = l0aSize_ / NUM_TWO / dtypeSize_;
    uint64_t hardCap = std::min({l0cCap, l1Cap, l0Cap});
    if (l0bSize_ > 0UL) {
        hardCap = std::min(hardCap, l0bSize_ / NUM_TWO / dtypeSize_);
    }
    hardCap = std::max<uint64_t>(ops::FloorAlign(hardCap, SYMM_BLOCK_ALIGN_16), SYMM_BLOCK_ALIGN_16);
    // Every work item (row-panel i, N-chunk nc) reduces over the full M axis
    // (m / block Mmads of block^3 MACs each, so the per-item cube cost grows
    // with the block). Balance the makespan against the core budget:
    // (m / block) * block^2 ~ (m * n * m) / cores  =>  block ~ sqrt(m * n / cores).
    const uint64_t coreBudget = std::max<uint64_t>(aicNum_, 1UL);
    const uint64_t balanceCap = static_cast<uint64_t>(
        std::sqrt(static_cast<double>(m_ * std::max<uint64_t>(n_, 1UL) / coreBudget)));
    uint64_t cand = std::min(hardCap, std::max<uint64_t>(balanceCap, SYMM_BLOCK_ALIGN_16));
    cand = std::max<uint64_t>(ops::FloorAlign(cand, SYMM_BLOCK_ALIGN_16), SYMM_BLOCK_ALIGN_16);
    return std::min(cand, hardCap);
}

ge::graphStatus GemmSymmInplacedTiling::DoTiling()
{
    // Orchestrator: extract/validate the symm inputs, pick the symmetric
    // square block under the hardware contracts, then persist the flat
    // tiling data, tiling key and block dim.
    OP_TILING_CHECK(GetShapeAttrsInfo() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "GetShapeAttrsInfo failed"), return ge::GRAPH_FAILED);
    auto platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "platformInfo is null"),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto socVersion = ascendcPlatform.GetSocVersion();
    OP_TILING_CHECK(
        socVersion != platform_ascendc::SocVersion::ASCEND950,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "GemmSymmInplaced only supports Ascend 950 / 350 (DAV_3510), current socVersion is %d",
                              static_cast<int32_t>(socVersion)),
        return ge::GRAPH_FAILED);
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    OP_TILING_CHECK(aicNum_ == 0UL || aivNum_ != aicNum_ * NUM_TWO,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "GemmSymmInplaced requires aicNum:aivNum = 1:2 (MIX), aicNum=%lu, aivNum=%lu",
                                          aicNum_, aivNum_),
                    return ge::GRAPH_FAILED);

    const uint64_t block = SelectSymmBlock();
    const uint64_t mBlocks = ops::CeilDiv(m_, block);
    const uint64_t nBlocks = ops::CeilDiv(n_, block);
    const uint64_t slots = mBlocks * nBlocks * std::max<uint64_t>(batch_, 1UL);
    const uint64_t usedCoreNum = std::min(slots, aicNum_);
    OP_LOGI("GemmSymmInplaced",
            "symm tiling: m=%lu n=%lu batch=%lu block=%lu (l0cCap-included) -> mBlocks=%lu nBlocks=%lu slots=%lu "
            "usedCoreNum=%lu",
            m_, n_, batch_, block, mBlocks, nBlocks, slots, usedCoreNum);

    // 空张量 no-op：n == 0 或 batch == 0 时输出无元素（与 aclnnGemmSymmInplaced 的空张量
    // 路径一致），工作项数为 0，kernel 各核在访问任何 GM 前直接返回。
    tilingData_ = {};
    tilingData_.m = static_cast<uint32_t>(m_);
    tilingData_.n = static_cast<uint32_t>(n_);
    tilingData_.k = static_cast<uint32_t>(m_); // reduction axis == a's symmetric axis
    tilingData_.batch = static_cast<uint32_t>(batch_);
    tilingData_.block = static_cast<uint32_t>(n_ == 0UL || batch_ == 0UL ? SYMM_BLOCK_ALIGN_16 : block);
    tilingData_.usedCoreNum = static_cast<uint32_t>(std::max<uint64_t>(usedCoreNum, 1UL));
    tilingData_.fillMode = (fillMode_ == FILL_MODE_LOW) ? 2U : 1U; // SYRK_FILL_MODE_LOW : UP
    tilingData_.alpha = alpha_;
    tilingData_.beta = beta_;
    context_->SetTilingKey(GetTilingKey());
    return PostTiling();
}

uint64_t GemmSymmInplacedTiling::GetTilingKey() const { return GET_TPL_TILING_KEY(SYMM_KERNEL_BASIC); }

ge::graphStatus GemmSymmInplacedTiling::PostTiling()
{
    const size_t sizeTilingData = sizeof(GemmSymmInplacedTilingData);
    OP_TILING_CHECK(sizeTilingData % sizeof(uint64_t) != 0,
                    OP_LOGE(context_->GetNodeName(), "tiling data size[%zu] is not aligned to 8", sizeTilingData),
                    return ge::GRAPH_FAILED);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    context_->GetRawTilingData()->SetDataSize(sizeTilingData);
    context_->SetBlockDim(tilingData_.usedCoreNum);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "workspaces is null"),
                    return ge::GRAPH_FAILED);
    // Workspace: the A-scheme prologue materialises every sanitized
    // symmetric diagonal block (per batch, per M block) once:
    //   batch * ceil(m / block) * block * block * dtype bytes.
    const uint64_t wsBlock = static_cast<uint64_t>(tilingData_.block);
    uint64_t wsBytes = 0UL;
    if (wsBlock != 0UL && m_ != 0UL && batch_ != 0UL) {
        const uint64_t wsMBlocks = ops::CeilDiv(m_, wsBlock);
        wsBytes = batch_ * wsMBlocks * wsBlock * wsBlock * dtypeSize_;
    }
    constexpr uint64_t WS_ALIGN = 512UL;
    wsBytes = (wsBytes + WS_ALIGN - 1UL) / WS_ALIGN * WS_ALIGN;
    workspaces[0] = static_cast<size_t>(wsBytes);

    auto tilingPtr = static_cast<GemmSymmInplacedTilingData*>(context_->GetRawTilingData()->GetData());
    *tilingPtr = tilingData_;
    return ge::GRAPH_SUCCESS;
}

} // namespace gemm_symm_inplaced
} // namespace optiling

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad_tiling.cpp
 * \brief ClampedSwigluGrad tiling implementation for Ascend950 (DAV_3510)
 *
 * Registration pattern: IMPL_OP_OPTILING + TilingParse<CompileInfo> (maxpoolgrad model)
 *
 * Tiling strategy (per DESIGN.md §5):
 *   - Multi-core: divide rows (T) evenly across AI Cores
 *   - UB: compute blkH from UB budget per DESIGN.md §5.4
 *   - ASCENDC_TPL_SEL_PARAM dispatch for 96 template combinations
 *
 * Platform info obtained via dual path (maxpoolgrad model):
 *   1. tilingContext->GetPlatformInfo() — available during actual tiling runtime
 *   2. CompileInfo (populated by TilingParse) — fallback during compile-time
 */

#include "clamped_swiglu_grad_tiling.h"
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {

// ── Input indices (per DESIGN.md §6 / def.cpp) ──────────────────────────────
constexpr int64_t GRAD_OUTPUT_INDEX = 0;
constexpr int64_t X_INDEX = 1;
constexpr int64_t WEIGHT_INDEX = 2;
constexpr int64_t YORIGIN_INDEX = 3;
constexpr int64_t GROUP_INDEX_INDEX = 4;

// ── Attr indices ───────────────────────────────────────────────────────────
constexpr int64_t CLAMPLIMIT_ATTR_INDEX = 0;

constexpr uint64_t WS_SYS_SIZE = 0U;

// ── Dtype key mapping per DESIGN.md §5.2 ──────────────────────────────────
constexpr uint64_t DTYPE_KEY_BF16 = 1;
constexpr uint64_t DTYPE_KEY_FP16 = 2;
constexpr uint64_t DTYPE_KEY_FP32 = 3;

// ═══════════════════════════════════════════════════════════════════════════
// GetPlatformInfo — dual path (maxpoolgrad model)
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::GetPlatformInfo()
{
    auto platformInfo = tilingContext->GetPlatformInfo();
    if (platformInfo != nullptr) {
        // Path 1: platform info available during actual tiling runtime
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNumAll_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = ubSizePlatform;
    } else {
        // Path 2: fallback via CompileInfo (populated by TilingParse)
        auto compileInfoPtr = tilingContext->GetCompileInfo<ClampedSwigluGradCompileInfo>();
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(tilingContext->GetNodeName(), "compileInfoPtr is null"),
            return ge::GRAPH_FAILED);
        coreNumAll_ = static_cast<int64_t>(compileInfoPtr->coreNum);
        ubSize_ = compileInfoPtr->ubSize;
    }

    OP_CHECK_IF(coreNumAll_ == 0, OP_LOGE(tilingContext->GetNodeName(), "coreNumAll is 0"), return ge::GRAPH_FAILED);

    OP_LOGD(
        tilingContext->GetNodeName(), "ClampedSwigluGradArch35Tiling GetPlatformInfo: coreNum=%ld, ubSize=%lu",
        coreNumAll_, ubSize_);
    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════════════════
// CalcDtype — extract grad_output dtype, validate, compute dtypeKey
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::CalcDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(GRAD_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    gradOutputDtype = inputDesc->GetDataType();
    OP_CHECK_IF(
        gradOutputDtype != ge::DT_FLOAT16 && gradOutputDtype != ge::DT_BF16 && gradOutputDtype != ge::DT_FLOAT,
        OP_LOGE(
            tilingContext->GetNodeName(), "grad_output dtype[%s] not supported",
            ge::TypeUtils::DataTypeToSerialString(gradOutputDtype).c_str()),
        return ge::GRAPH_FAILED);

    if (gradOutputDtype == ge::DT_BF16)
        dtypeKey_ = DTYPE_KEY_BF16;
    else if (gradOutputDtype == ge::DT_FLOAT16)
        dtypeKey_ = DTYPE_KEY_FP16;
    else if (gradOutputDtype == ge::DT_FLOAT)
        dtypeKey_ = DTYPE_KEY_FP32;

    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════════════════
// CheckShape — validate grad_output=(T,H), x=(T,2H), H>0
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::CheckShape()
{
    auto gradOutputStorageShape = tilingContext->GetInputShape(GRAD_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradOutputStorageShape);
    const gert::Shape& gradOutputShape = gradOutputStorageShape->GetStorageShape();

    OP_CHECK_IF(
        gradOutputShape.GetDimNum() != 2,
        OP_LOGE(
            tilingContext->GetNodeName(), "grad_output must be 2D (T, H), got %ld dims.", gradOutputShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    totalRows_ = gradOutputShape.GetDim(0);
    H_ = gradOutputShape.GetDim(1);

    auto xStorageShape = tilingContext->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xStorageShape);
    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    dim2H_ = xShape.GetDim(1);

    OP_CHECK_IF(
        xShape.GetDim(0) != totalRows_,
        OP_LOGE(
            tilingContext->GetNodeName(), "x.shape[0]=%ld != grad_output.shape[0]=%ld", xShape.GetDim(0), totalRows_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dim2H_ != H_ * 2, OP_LOGE(tilingContext->GetNodeName(), "x.shape[1]=%ld != 2*H=%ld", dim2H_, H_ * 2),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(H_ <= 0, OP_LOGE(tilingContext->GetNodeName(), "H=%ld must be > 0", H_), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════════════════
// ParseOptionalInputs — check weight / group_index presence
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::ParseOptionalInputs()
{
    isWeight_ = (tilingContext->GetInputShape(WEIGHT_INDEX) != nullptr) ? 1 : 0;
    isYOrigin_ = (tilingContext->GetInputShape(YORIGIN_INDEX) != nullptr) ? 1 : 0;
    isGroupIndex_ = (tilingContext->GetInputShape(GROUP_INDEX_INDEX) != nullptr) ? 1 : 0;

    // Coupling constraint: if weight present, grad_weight must be present
    if (isWeight_ == 1) {
        auto gradWeightOut = tilingContext->GetOutputShape(1);
        OP_CHECK_IF(
            gradWeightOut == nullptr,
            OP_LOGE(tilingContext->GetNodeName(), "grad_weight must be non-null when weight is present"),
            return ge::GRAPH_FAILED);
    }

    // Compute groupIndexG_ from group_index shape when present
    if (isGroupIndex_ == 1) {
        auto groupIndexStorageShape = tilingContext->GetInputShape(GROUP_INDEX_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext, groupIndexStorageShape);
        const gert::Shape& groupIndexShape = groupIndexStorageShape->GetStorageShape();
        groupIndexG_ = groupIndexShape.GetDim(0);
    }

    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════════════════
// ParseAttrs — read clamp_limit attribute
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::ParseAttrs()
{
    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    const float* clampLimitAttr = attrs->GetAttrPointer<float>(CLAMPLIMIT_ATTR_INDEX);
    if (clampLimitAttr != nullptr && *clampLimitAttr > 0) {
        hasClamp_ = 1;
        clampLimit_ = *clampLimitAttr;
    } else {
        hasClamp_ = 0;
        clampLimit_ = 0.0f;
    }
    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════════════════
// CalcTilingStrategy — compute blkH, multi-core split, fill tiling data
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::CalcTilingStrategy()
{
    // ── Compute aligned dimensions ─────────────────────────────────────────
    int64_t HA = ((H_ + 7) / 8) * 8;
    int64_t dim2HA = HA * 2;
    constexpr int64_t FP32_ALIGN = 8;
    constexpr int64_t FP32_BYTES = 4;

    // Input dtype size
    int64_t dt = 0;
    if (gradOutputDtype == ge::DT_FLOAT)
        dt = 4;
    else if (gradOutputDtype == ge::DT_FLOAT16 || gradOutputDtype == ge::DT_BF16)
        dt = 2;
    else
        dt = 4; // fallback

    // ── UB budget calculation ──────────────────────────────────────────────
    int64_t ubAvailable = static_cast<int64_t>(ubSize_);
    int64_t ubMargin = 8 * 1024; // 8KB margin for queue management overhead
    int64_t ubUsable = ubAvailable - ubMargin;

    OP_CHECK_IF(
        ubUsable <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "UB too small: available=%ld, margin=%ld", ubAvailable, ubMargin),
        return ge::GRAPH_FAILED);

    // ── Determine splitHidden ──────────────────────────────────────────────
    // UB budget per row (address-reuse layout, SwigluGroupQuant-inspired):
    //   BF16/FP16 VECCALC: dyDgBuf(HA*4) + xDxOutBuf(dim2HA* 4) + yoBuf(HA*4 if HTK+ HYO) = 3~4 HA*4 bytes; 4~ HA*4 if
    //   HTK+ !HYO, else 3*HA*4) FP32 VECCALC: 0 bytes (ProcessRowVf reads/writes Queue buffers directly) IO queues per
    //   row (DB=2 for dy/x, DB=1 for others):
    //     dyQ(2*HA*dt) + xQ(2*dim2HA*dt) + dxOutQ(dim2HA*dt) + yOriginQ(HA*dt if HTK + HYO, DB=1) = 8*HA*dt bytes
    //     yOriginQ(HA*dt if HTK+HYO, DB=1) = HA*dt bytes
    // If a single row cannot fit in UB, enable splitHidden
    int64_t veccalcPerRow = (dt < FP32_BYTES) ? (3 * HA * FP32_BYTES) : 0;
    int64_t ioQueuesPerRow = (2 * HA + 2 * dim2HA + dim2HA) * dt;
    // yOrigin overhead: yoBuf VECCALC (BF16/FP16 only) + yOriginQ IO
    if (isWeight_ && isYOrigin_) {
        if (dt < FP32_BYTES) {
            veccalcPerRow += HA * FP32_BYTES; // yoBuf_: Cast(yOrigin→FP32)
        }
        ioQueuesPerRow += HA * dt; // yOriginQ_ (DB=1)
    }
    int64_t totalPerRowNormal = veccalcPerRow + ioQueuesPerRow;

    int64_t HTK = isWeight_;
    int64_t topkOverhead = HTK ? (((8 + 7) / 8) * 8) * 4 + (((8 + 7) / 8) * 8) * 4 : 0;
    ubUsable -= topkOverhead;

    int64_t splitHidden = 0;
    int64_t ubChunkH = HA;       // default: whole row per chunk
    int64_t numChunksPerRow = 1; // default: single chunk
    int64_t blkH = 0;

    if (totalPerRowNormal > ubUsable) {
        // ── splitHidden=1: H too large for UB, chunk processing required ──
        splitHidden = 1;

        // Per-chunk UB cost (address-reuse layout, DB=1 for all queues in chunk mode):
        //   BF16/FP16 VECCALC: 3~4*ubChunkH*4 bytes (dyDgBuf + xDxOutBuf + yoBuf if HTK+HYO)
        //   FP32 VECCALC: 0 bytes (no intermediate buffers)
        //   IO queues: 5~6*ubChunkH*dt bytes (dyQ+xQ+dxOutQ+yOriginQ if HTK+HYO, DB=1)
        //   dwAccum: numChunksPerRow*4 bytes (small, accounted in fixed overhead)
        //   topk/dw per row: already subtracted above
        int64_t veccalcBytesPerChunkElement = (dt < FP32_BYTES) ? (3 * FP32_BYTES) : 0;
        int64_t bytesPerChunkElement = veccalcBytesPerChunkElement + 5 * dt;
        if (isWeight_ && isYOrigin_) {
            if (dt < FP32_BYTES) {
                veccalcBytesPerChunkElement += FP32_BYTES; // yoBuf_ per element
            }
            bytesPerChunkElement += dt; // yOriginQ_ per element (DB=1)
        }
        int64_t chunkFixedOverhead = 128; // dwAccum + queue management + margin
        ubChunkH = FloorAlign((ubUsable - chunkFixedOverhead) / bytesPerChunkElement, FP32_ALIGN);
        if (ubChunkH < FP32_ALIGN)
            ubChunkH = FP32_ALIGN; // minimum 8 elements per chunk
        if (ubChunkH > HA)
            ubChunkH = HA;                           // don't exceed row length
        ubChunkH = FloorAlign(ubChunkH, FP32_ALIGN); // re-align after clamping

        numChunksPerRow = CeilDiv(HA, ubChunkH);

        // In splitHidden mode, process one row at a time (blkH=1)
        blkH = 1;
    } else {
        // ── splitHidden=0: normal mode, full row fits in UB ──────────────
        splitHidden = 0;
        ubChunkH = HA;
        numChunksPerRow = 1;

        blkH = ubUsable / totalPerRowNormal;
        blkH = FloorAlign(blkH, FP32_ALIGN);
        if (blkH < FP32_ALIGN)
            blkH = FP32_ALIGN; // minimum blkH = 8 rows
        if (blkH > totalRows_)
            blkH = totalRows_;
        blkH = FloorAlign(blkH, FP32_ALIGN); // re-align after clamping
    }

    // ── Multi-core: divide rows evenly ─────────────────────────────────────
    int64_t coreNum = coreNumAll_;
    int64_t rFB = CeilDiv(totalRows_, coreNum);
    rFB = CeilDiv(rFB, blkH) * blkH;
    int64_t usedCoreNum = CeilDiv(totalRows_, rFB);

    // ── Fill tiling data using direct field assignment (RegBase pattern) ────
    tiling->coreNumAll = coreNum;
    tiling->totalRows = totalRows_;
    tiling->H = H_;
    tiling->blkH = blkH;
    tiling->splitHidden = splitHidden;
    tiling->clampLimit = clampLimit_;
    tiling->groupIndexG = groupIndexG_;
    tiling->ubChunkH = ubChunkH;
    tiling->numChunksPerRow = numChunksPerRow;
    tiling->blockFactor = rFB;

    // ── Determine schMode (SIMT vs RegBase) ──────────────────────────────
    constexpr int64_t VL_FP32_ARCH35 = 64;
    schMode_ = ((totalRows_ < coreNumAll_ / 2) || (H_ < VL_FP32_ARCH35 / 2)) ? TPL_SIMT_KERNEL : TPL_REGBASE_KERNEL;

    OP_LOGD(
        tilingContext->GetNodeName(),
        "CalcTilingStrategy: coreNum=%ld, T=%ld, H=%ld, HA=%ld, blkH=%ld, rFB=%ld, usedCores=%ld, "
        "splitHidden=%ld, ubChunkH=%ld, numChunksPerRow=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld, "
        "hasClamp=%ld, clampLimit=%.2f, schMode=%ld",
        coreNum, totalRows_, H_, HA, blkH, rFB, usedCoreNum, splitHidden, ubChunkH, numChunksPerRow, isWeight_,
        isYOrigin_, isGroupIndex_, hasClamp_, clampLimit_, schMode_);

    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════════════════
// SetTilingData — workspace + ASCENDC_TPL_SEL_PARAM dispatch
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::SetTilingData() const
{
    OP_LOGD(tilingContext->GetNodeName(), "ClampedSwigluGradArch35Tiling SetTilingData enter.");

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    // ASCENDC_TPL_SEL_PARAM dispatch (per DESIGN.md §5.2):
    //   hasClamp, isWeight, isGroupIndex, gradOutputDtype
    ASCENDC_TPL_SEL_PARAM(
        tilingContext, static_cast<uint32_t>(schMode_), static_cast<uint32_t>(hasClamp_),
        static_cast<uint32_t>(isWeight_), static_cast<uint32_t>(isYOrigin_), static_cast<uint32_t>(isGroupIndex_),
        static_cast<uint32_t>(gradOutputDtype));

    OP_LOGD(tilingContext->GetNodeName(), "ClampedSwigluGradArch35Tiling SetTilingData exit.");
    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════════════════
// RunTiling — main orchestration (per DESIGN.md §5)
// ═══════════════════════════════════════════════════════════════════════════

ge::graphStatus ClampedSwigluGradArch35Tiling::RunTiling()
{
    OP_LOGD(tilingContext->GetNodeName(), "ClampedSwigluGradArch35Tiling RunTiling enter.");

    // Step 1: Get platform info (dual path: platformInfo or CompileInfo)
    OP_CHECK_IF(
        GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "GetPlatformInfo failed"),
        return ge::GRAPH_FAILED);

    // Step 2: Extract dtype
    OP_CHECK_IF(
        CalcDtype() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcDtype failed"),
        return ge::GRAPH_FAILED);

    // Step 3: Check shape constraints
    OP_CHECK_IF(
        CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CheckShape failed"),
        return ge::GRAPH_FAILED);

    // Step 4: Parse optional inputs
    OP_CHECK_IF(
        ParseOptionalInputs() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "ParseOptionalInputs failed"),
        return ge::GRAPH_FAILED);

    // Step 5: Parse attrs (clamp_limit)
    OP_CHECK_IF(
        ParseAttrs() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "ParseAttrs failed"),
        return ge::GRAPH_FAILED);

    // Step 6: Get tilingdata address in context and zero-initialize (RegBase pattern)
    tiling = tilingContext->GetTilingData<ClampedSwigluGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ClampedSwigluGradTilingData), 0, sizeof(ClampedSwigluGradTilingData)) != EOK,
        OP_LOGE(tilingContext->GetNodeName(), "memset tiling data error"), return ge::GRAPH_FAILED);

    // Step 7: Handle empty tensor (per DESIGN.md §9.5)
    if (totalRows_ == 0 || H_ == 0) {
        tiling->coreNumAll = coreNumAll_;
        tiling->totalRows = 0;
        tiling->H = 0;
        tiling->blkH = 0;
        tiling->splitHidden = 0;
        tiling->clampLimit = 0.0f;
        tiling->blockFactor = 0;
        tiling->groupIndexG = 0;
        tiling->ubChunkH = 0;
        tiling->numChunksPerRow = 0;
        tilingContext->SetBlockDim(1);
        schMode_ = TPL_REGBASE_KERNEL;
        ASCENDC_TPL_SEL_PARAM(
            tilingContext, static_cast<uint32_t>(schMode_), static_cast<uint32_t>(hasClamp_),
            static_cast<uint32_t>(isWeight_), static_cast<uint32_t>(isYOrigin_), static_cast<uint32_t>(isGroupIndex_),
            static_cast<uint32_t>(gradOutputDtype));
        return ge::GRAPH_SUCCESS;
    }

    // Step 8: Calculate tiling strategy (blkH, multi-core split)
    OP_CHECK_IF(
        CalcTilingStrategy() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "CalcTilingStrategy failed"),
        return ge::GRAPH_FAILED);

    // Step 9: Set blockDim — rows-only split for both SIMD and SIMT
    // SIMT: divide rows across cores (same as RegBase), threads stride-loop over assigned rows
    if (schMode_ == TPL_SIMT_KERNEL) {
        int64_t simtRowsPerCore = CeilDiv(totalRows_, coreNumAll_);
        int64_t simtUsedCoreNum = CeilDiv(totalRows_, simtRowsPerCore);
        tilingContext->SetBlockDim(simtUsedCoreNum);
    } else {
        int64_t usedCoreNum = CeilDiv(totalRows_, tiling->blockFactor);
        tilingContext->SetBlockDim(usedCoreNum);
    }

    // Step 10: Finalize tiling data and template dispatch
    return SetTilingData();
}

// ═══════════════════════════════════════════════════════════════════════════
// Registration — IMPL_OP_OPTILING + TilingParse<CompileInfo> (maxpoolgrad model)
// ═══════════════════════════════════════════════════════════════════════════

static ge::graphStatus Tiling4ClampedSwigluGradArch35(gert::TilingContext* tilingContextGen)
{
    OP_LOGD(tilingContextGen->GetNodeName(), "Tiling4ClampedSwigluGradArch35 is running.");
    ClampedSwigluGradArch35Tiling arch35OpTiling(tilingContextGen);
    return arch35OpTiling.RunTiling();
}

static ge::graphStatus TilingPrepare4ClampedSwigluGradArch35(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Enter TilingPrepare4ClampedSwigluGradArch35.");

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null in TilingParse"),
        return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<ClampedSwigluGradCompileInfo>();
    OP_CHECK_IF(
        compileInfoPtr == nullptr, OP_LOGE(context, "compileInfoPtr is null in TilingParse"), return ge::GRAPH_FAILED);

    // Populate CompileInfo from platform info (maxpoolgrad model)
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);

    OP_LOGD(
        context->GetNodeName(), "TilingPrepare4ClampedSwigluGradArch35: coreNum=%lu, ubSize=%lu",
        compileInfoPtr->coreNum, compileInfoPtr->ubSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ClampedSwigluGrad)
    .Tiling(Tiling4ClampedSwigluGradArch35)
    .TilingParse<ClampedSwigluGradCompileInfo>(TilingPrepare4ClampedSwigluGradArch35);

} // namespace optiling
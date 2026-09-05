/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta_tiling_arch35.cpp
 * \brief arch35 dynamic tiling for INTrainingUpdateGradGammaBeta (M-split multi-core, 6-field
 *        superset tiling data, TPL template-parameter dispatch).
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/in_training_update_grad_gamma_beta_tiling_data.h"
#include "../../op_kernel/arch35/in_training_update_grad_gamma_beta_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;
using Ops::Base::FloorDiv;

namespace {
constexpr int64_t INPUT_RES_GAMMA_IDX = 0;
constexpr int64_t INPUT_RES_BETA_IDX = 1;

constexpr int64_t FLOAT_BYTES = 4;
// Small shapes (both inputs together <= 32KB) stay on one AIV to avoid multi-core scheduling
// overhead (sibling INTrainingUpdateGrad SINGLE_AIV_THRESHOLD_BYTES precedent).
constexpr int64_t SINGLE_AIV_THRESHOLD_BYTES = 32L * 1024L;
// 6-buffer UB budget divisor: 2 inputQueue buffers + 4 acc/comp TBufs => tileCapacity <= UB / 24
// (in fp32 elements), further tightened for the per-buffer 256B register-load slack below.
constexpr int64_t UB_BUDGET_DIVISOR = 24;
// A full vector register load fetches 256B regardless of the mask, so every buffer that is read
// by the register path is allocated with +256B slack (sibling full_load.h precedent). 6 buffers
// => 6 * 256B reserved on top of the 6 * tileCapacity * 4B budget.
constexpr int64_t REG_LOAD_SLACK_BYTES = 6L * 256L;
// 32B UB block granularity in fp32 elements (row stride / tileCapacity alignment unit).
constexpr int64_t UB_ELEMENT_ALIGN = 8;
// One vector register = 64 fp32 elements; aligning tileCapacity to it makes the full-width case
// free of any tail over-read inside acc/comp buffers.
constexpr int64_t VF_ELEMENT_ALIGN = 64;
// Row-batch gather upper bound. DataCopyPad blockCount is documented as <= 4095, but on DAV_3510
// a strided 2D DataCopyPad (srcStride > 0) has a measured implicit hardware cap of ~29-32 rows
// beyond which rows are silently dropped (ascendc-api-best-practices api-datacopy.md), so the
// batch is conservatively clamped to 32 rows (defence #1 of that guide).
constexpr int64_t MAX_ROW_BATCH = 32;
} // namespace

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is %lld, get core num failed", static_cast<long long>(coreNum)),
                return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0, get ub size failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus INTrainingUpdateGradGammaBetaTilingFunc(gert::TilingContext* context)
{
    // 1. Platform query (dynamic, no hardcoded core count / UB size).
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Entry validation (error_code: shape_mismatch).
    auto resGammaShapePtr = context->GetInputShape(INPUT_RES_GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, resGammaShapePtr);
    const gert::Shape& resGammaShape = resGammaShapePtr->GetStorageShape();
    // rank=0 scalar input is outside the contract (dim0 does not exist, (N, M) is not derivable).
    OP_CHECK_IF(resGammaShape.GetDimNum() == 0,
                OP_LOGE(context->GetNodeName(), "res_gamma must be at least 1D (reduce over dim0), got a rank-0 scalar "
                                                "[shape_mismatch]"),
                return ge::GRAPH_FAILED);

    auto resBetaShapePtr = context->GetInputShape(INPUT_RES_BETA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, resBetaShapePtr);
    // Defensive check: the kernel visits both tensors with the same (N, M); a shape mismatch would
    // cause GM out-of-bounds access (memory safety, not just a wrong result).
    OP_CHECK_IF(resBetaShapePtr->GetStorageShape() != resGammaShape,
                OP_LOGE(context->GetNodeName(), "res_beta shape must be identical to res_gamma shape [shape_mismatch]"),
                return ge::GRAPH_FAILED);

    // 3. ND flatten: N = dims[0] (reduction axis is fixed dim0 for NCHW / NHWC / NDC1HWC0),
    //    M = product of the remaining dims (== totalElements / N when N > 0).
    const int64_t reduceCount = resGammaShape.GetDim(0);
    int64_t outputElements = 1;
    for (size_t dim = 1; dim < resGammaShape.GetDimNum(); ++dim) {
        outputElements *= resGammaShape.GetDim(dim);
    }

    auto resGammaDesc = context->GetInputDesc(INPUT_RES_GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, resGammaDesc);
    const ge::DataType resGammaDataType = resGammaDesc->GetDataType();

    // 4. M-split core count: single AIV below the 32KB threshold, otherwise min(cores, M).
    //    Overflow-safe: factors beyond the threshold element-pair count are never multiplied.
    constexpr int64_t thresholdElemPairs = SINGLE_AIV_THRESHOLD_BYTES / (2 * FLOAT_BYTES);
    const bool belowThreshold = (reduceCount <= thresholdElemPairs) && (outputElements <= thresholdElemPairs) &&
                                (reduceCount * outputElements * 2 * FLOAT_BYTES <= SINGLE_AIV_THRESHOLD_BYTES);
    int64_t usedCoreNum = 1;
    if (!belowThreshold) {
        usedCoreNum = (coreNum < outputElements) ? coreNum : outputElements;
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
    }

    // 5. Tiling parameters (direct formulas, no binary search).
    const int64_t blockFactor = CeilDiv(outputElements, usedCoreNum);
    // tileCapacity: fp32-element budget of one 6-buffer slot (6 buffers x 4B per element => the
    // divisor 24 already includes the element size). Tightened vs the plain UB/24 formula by the
    // 6x256B register-load slack and aligned to one vector register (64 fp32) so the full-width
    // case (tileElements == tileCapacity) reads stay exactly in-bounds.
    const int64_t ubAvailBytes = static_cast<int64_t>(ubSize) - REG_LOAD_SLACK_BYTES;
    OP_CHECK_IF(ubAvailBytes < UB_BUDGET_DIVISOR,
                OP_LOGE(context, "ubSize %lu is too small for the 6-buffer model", static_cast<unsigned long>(ubSize)),
                return ge::GRAPH_FAILED);
    int64_t tileCapacity = FloorAlign(ubAvailBytes / UB_BUDGET_DIVISOR, VF_ELEMENT_ALIGN);
    OP_CHECK_IF(tileCapacity < 1,
                OP_LOGE(context, "tileCapacity is 0, ubSize %lu is too small", static_cast<unsigned long>(ubSize)),
                return ge::GRAPH_FAILED);

    int64_t tileElements = (blockFactor < tileCapacity) ? blockFactor : tileCapacity;
    if (tileElements < 1) {
        tileElements = 1; // M == 0 degenerate case: keep buffer allocation valid, kernel returns early
    }
    // In-UB row stride of the row-batch tile: DataCopyPad (Normal) pads each block to 32B.
    const int64_t rowStrideElements = CeilDiv(tileElements, UB_ELEMENT_ALIGN) * UB_ELEMENT_ALIGN;
    // Row-batch size: fill one inputQueue single buffer, bounded by min(N, hardware row cap).
    int64_t rowBatchLimit = (reduceCount < MAX_ROW_BATCH) ? reduceCount : MAX_ROW_BATCH;
    if (rowBatchLimit < 1) {
        rowBatchLimit = 1; // N == 0: the row loop simply does not execute
    }
    int64_t rowsPerBatch = FloorDiv(tileCapacity, rowStrideElements);
    if (rowsPerBatch > rowBatchLimit) {
        rowsPerBatch = rowBatchLimit;
    }
    if (rowsPerBatch < 1) {
        rowsPerBatch = 1;
    }

    // 6. Fill the tiling data.
    INTrainingUpdateGradGammaBetaTilingData* tiling = context->GetTilingData<INTrainingUpdateGradGammaBetaTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(INTrainingUpdateGradGammaBetaTilingData), 0,
                         sizeof(INTrainingUpdateGradGammaBetaTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    tiling->reduceCount = static_cast<uint64_t>(reduceCount);
    tiling->outputElements = static_cast<uint64_t>(outputElements);
    tiling->blockFactor = static_cast<uint64_t>(blockFactor);
    tiling->tileElements = static_cast<uint32_t>(tileElements);
    tiling->rowsPerBatch = static_cast<uint32_t>(rowsPerBatch);
    tiling->usedCoreNum = static_cast<uint32_t>(usedCoreNum);

    // 7. Workspace: general lib-api allowance (no cross-core reduction, nothing actually used).
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();

    // 8. Block dim + TPL template-parameter selection (single fp32 instance).
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(resGammaDataType));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForINTrainingUpdateGradGammaBeta([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct INTrainingUpdateGradGammaBetaCompileInfo {};

IMPL_OP_OPTILING(INTrainingUpdateGradGammaBeta)
    .Tiling(INTrainingUpdateGradGammaBetaTilingFunc)
    .TilingParse<INTrainingUpdateGradGammaBetaCompileInfo>(TilingParseForINTrainingUpdateGradGammaBeta);

} // namespace optiling

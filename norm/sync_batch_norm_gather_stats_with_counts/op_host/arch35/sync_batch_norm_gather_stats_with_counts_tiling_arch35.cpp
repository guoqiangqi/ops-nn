/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_arch35.cpp
 * \brief Tiling implementation for SyncBatchNormGatherStatsWithCounts on arch35
 */

#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "norm/sync_batch_norm_gather_stats_with_counts/op_host/arch35/sync_batch_norm_gather_stats_with_counts_tiling_arch35.h"
#include "norm/sync_batch_norm_gather_stats_with_counts/op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_data.h"
#include "norm/sync_batch_norm_gather_stats_with_counts/op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_key.h"

using namespace ge;

namespace optiling {

// ========================================================================
// Compile info (empty for this operator)
// ========================================================================
struct SyncBatchNormGatherStatsWithCountsCompileInfo {};

// ========================================================================
// 1. GetPlatformInfo
// ========================================================================
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, PlatformInfo& info)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    info.coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(info.coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, info.ubSize);
    OP_CHECK_IF(info.ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    info.blockSize = static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context));
    OP_CHECK_IF(info.blockSize == 0, OP_LOGE(context, "blockSize is 0"), return ge::GRAPH_FAILED);

    info.cacheLineSize = static_cast<uint64_t>(Ops::Base::GetCacheLineSize(context));
    OP_CHECK_IF(info.cacheLineSize == 0, OP_LOGE(context, "cacheLineSize is 0"), return ge::GRAPH_FAILED);

    info.vectorSize = static_cast<uint64_t>(Ops::Base::GetVRegSize(context));
    OP_CHECK_IF(info.vectorSize == 0, OP_LOGE(context, "vectorSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ========================================================================
// 2. GetShapeAttrsInfo — validate, extract, fuse axes
// ========================================================================
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, ShapeAttrsInfo& info)
{
    // dtype validation
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc0 = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc0);
    ge::DataType dataType = inputDesc0->GetDataType();
    OP_CHECK_IF(supportedDtype.count(dataType) == 0,
        OP_LOGE(context, "unsupported dtype, only fp32/fp16/bf16 supported"),
        return ge::GRAPH_FAILED);
    info.dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));

    // Validate: all 4 preReduce inputs have same shape
    auto inputShape0 = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape0);
    auto shape0 = Ops::NN::OpTiling::EnsureNotScalar(inputShape0->GetStorageShape());
    int64_t rank = shape0.GetDimNum();

    for (size_t i = 1; i <= kInputMeanBcIndex; i++) {
        auto inputShapeI = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShapeI);
        auto shapeI = Ops::NN::OpTiling::EnsureNotScalar(inputShapeI->GetStorageShape());
        OP_CHECK_IF(shapeI.GetDimNum() != rank,
            OP_LOGE(context, "preReduce input[%zu] rank=%lld != input[0] rank=%lld",
                i, static_cast<long long>(shapeI.GetDimNum()), static_cast<long long>(rank)),
            return ge::GRAPH_FAILED);
        for (int64_t d = 0; d < rank; d++) {
            OP_CHECK_IF(shapeI.GetDim(d) != shape0.GetDim(d),
                OP_LOGE(context, "preReduce input[%zu] dim[%lld]=%lld != input[0] dim[%lld]=%lld",
                    i, static_cast<long long>(d), static_cast<long long>(shapeI.GetDim(d)),
                    static_cast<long long>(d), static_cast<long long>(shape0.GetDim(d))),
                return ge::GRAPH_FAILED);
        }
    }

    // Validate: 2 postReduce inputs have same (1, C) or (C,) shape
    auto inputShapeCS = context->GetInputShape(kInputCountSumIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapeCS);
    auto shapeCS = Ops::NN::OpTiling::EnsureNotScalar(inputShapeCS->GetStorageShape());

    auto inputShapeRV = context->GetInputShape(kInputRunningVarIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapeRV);
    auto shapeRV = Ops::NN::OpTiling::EnsureNotScalar(inputShapeRV->GetStorageShape());

    OP_CHECK_IF(shapeCS.GetDimNum() != shapeRV.GetDimNum(),
        OP_LOGE(context, "postReduce inputs rank mismatch: count_sum=%lld running_var=%lld",
            static_cast<long long>(shapeCS.GetDimNum()), static_cast<long long>(shapeRV.GetDimNum())),
        return ge::GRAPH_FAILED);

    // Fuse axes: R = dim[0], A = product of remaining dims
    info.r = shape0.GetDim(0);
    int64_t preA = 1;
    for (int64_t d = 1; d < rank; d++) {
        preA *= shape0.GetDim(d);
    }

    int64_t postA = shapeCS.GetShapeSize();
    OP_CHECK_IF(preA != postA,
        OP_LOGE(context, "A-axis mismatch: preReduce A=%lld vs postReduce A=%lld",
            static_cast<long long>(preA), static_cast<long long>(postA)),
        return ge::GRAPH_FAILED);
    info.a = preA;

    // Get attrs
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* momentumPtr = attrs->GetFloat(kMomentumAttrIndex);
    const float* epsilonPtr = attrs->GetFloat(kEpsilonAttrIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, momentumPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilonPtr);
    info.momentum = *momentumPtr;
    info.epsilon = *epsilonPtr;

    return ge::GRAPH_SUCCESS;
}

// ========================================================================
// 3. CalcTilingInfo — compute tiling parameters
// ========================================================================

// Solve r.i given a.i and available UB space (Scenario 1: A != 1)
static int64_t SolveRFactor(int64_t aI, int64_t dSize, uint64_t ubAvail)
{
    // Constraint: aI * rI * dSize * DB + aI * rI * dSize * 2 + aI * rI * kFp32Size * 2 + aI * 2 * dSize <= ubAvail
    int64_t denom = aI * (dSize * kInputSizeFactor + kFp32Size * kTmpSizeFactor);
    int64_t numer = static_cast<int64_t>(ubAvail) - aI * kOutputSizeFactor * dSize;
    if (denom <= 0 || numer <= 0) {
        return 0;
    }
    return numer / denom;
}

// Solve a.i.new given r.i = R (Scenario 1, sub-case 2)
static int64_t SolveAFactorNew(int64_t rVal, int64_t dSize, uint64_t ubAvail)
{
    int64_t denom = rVal * (dSize * kInputSizeFactor + kFp32Size * kTmpSizeFactor) + kOutputSizeFactor * dSize;
    int64_t numer = static_cast<int64_t>(ubAvail);
    if (denom <= 0 || numer <= 0) {
        return 0;
    }
    return numer / denom;
}

// Solve r.i for Scenario 2 (A == 1)
static int64_t SolveRFactorPureR(int64_t dSize, uint64_t ubAvail, uint64_t blockSize)
{
    int64_t denom = dSize * kInputSizeFactor + kFp32Size * kTmpSizeFactor;
    int64_t numer = static_cast<int64_t>(ubAvail) - kOutputSizeFactor * static_cast<int64_t>(blockSize);
    if (denom <= 0 || numer <= 0) {
        return 0;
    }
    return numer / denom;
}

// Dynamically adjust rUbFactor / rBlkCnt for group template to maximize core utilization
static void AdjustGroupCoreUsage(int64_t& rUbFactor, int64_t& rBlkCnt, int64_t r,
    int64_t aO, int64_t coreNum, int64_t dSize, uint64_t ubAvail, uint64_t cacheLineSize)
{
    int64_t rIMin = kMinUbCopySize / dSize;
    if (rIMin <= 0) rIMin = 1;
    while (rBlkCnt * aO <= coreNum / kCoreUsageThresholdDiv && rUbFactor > rIMin && rBlkCnt < r) {
        rBlkCnt++;
        int64_t candidateRBF = Ops::Base::CeilDiv(r, rBlkCnt);
        int64_t candidateRUF = SolveRFactor(1, dSize, ubAvail);
        if (candidateRUF <= 0) break;
        candidateRUF = Ops::Base::FloorAlign(candidateRUF, static_cast<int64_t>(cacheLineSize) / dSize);
        if (candidateRUF <= 0) candidateRUF = 1;
        rUbFactor = candidateRUF;
        if (candidateRBF <= rUbFactor) {
            rUbFactor = candidateRBF;
        }
    }
}

static ge::graphStatus CalcTilingInfo(gert::TilingContext* context,
    const PlatformInfo& platInfo, const ShapeAttrsInfo& shapeInfo,
    bool& isGroup, bool& isRA,
    SyncBatchNormGatherStatsWithCountsTilingData& td)
{
    int64_t R = shapeInfo.r;
    int64_t A = shapeInfo.a;
    int64_t dSize = shapeInfo.dtypeSize;
    uint64_t ubAvail = platInfo.ubSize - static_cast<uint64_t>(kCacheBufUbSize);
    int64_t blockPerDtype = static_cast<int64_t>(platInfo.blockSize) / dSize;
    int64_t cacheLinePerDtype = static_cast<int64_t>(platInfo.cacheLineSize) / dSize;

    int64_t rUbFactor = 0, aUbFactor = 0, aBlkFactor = 0;
    int64_t usedCoreNum = 0;

    if (A == 1) {
        // ====================================================================
        // Scenario 2: A == 1 (Pure R)
        // ====================================================================
        isRA = false;

        int64_t rI = SolveRFactorPureR(dSize, ubAvail, platInfo.blockSize);
        OP_CHECK_IF(rI <= 0,
            OP_LOGE(context, "R-only: ub too small, rI=%lld, ubAvail=%llu",
                static_cast<long long>(rI), static_cast<unsigned long long>(ubAvail)),
            return ge::GRAPH_FAILED);
        rI = Ops::Base::FloorAlign(rI, cacheLinePerDtype > 0 ? cacheLinePerDtype : 1);
        if (rI <= 0) rI = 1;

        int64_t rBf = Ops::Base::CeilDiv(R, platInfo.coreNum);
        rBf = Ops::Base::CeilAlign(rBf, cacheLinePerDtype > 0 ? cacheLinePerDtype : 1);
        rBf = std::max(rBf, kMinUbCopySize / dSize);
        rBf = std::min(rBf, R);

        rUbFactor = std::min(rBf, rI);
        aUbFactor = 1;
        aBlkFactor = 1;
        usedCoreNum = Ops::Base::CeilDiv(R, rBf);
        isGroup = (usedCoreNum > 1);

        if (isGroup) {
            td.rBlkCnt = usedCoreNum;
            td.rBlkFactor = rBf;
        }
    } else {
        // ====================================================================
        // Scenario 1: A != 1 (RA)
        // ====================================================================
        isRA = true;

        int64_t aI = std::min(A, cacheLinePerDtype > 0 ? cacheLinePerDtype : 1);
        aI = Ops::Base::CeilAlign(aI, blockPerDtype > 0 ? blockPerDtype : 1);
        if (aI <= 0) aI = 1;

        int64_t rI = SolveRFactor(aI, dSize, ubAvail);
        OP_CHECK_IF(rI <= 0,
            OP_LOGE(context, "RA: ub too small, rI=%lld, aI=%lld, ubAvail=%llu",
                static_cast<long long>(rI), static_cast<long long>(aI),
                static_cast<unsigned long long>(ubAvail)),
            return ge::GRAPH_FAILED);

        if (rI < R) {
            // R cannot be loaded once
            rUbFactor = rI;
            aUbFactor = aI;
            int64_t aO = Ops::Base::CeilDiv(A, aI);

            if (aO <= platInfo.coreNum / kCoreUsageThresholdDiv) {
                // Group template via R-axis multi-core
                isGroup = true;
                int64_t rBlkCnt = platInfo.coreNum / aO;
                int64_t rO = Ops::Base::CeilDiv(R, rI);
                rBlkCnt = std::min(rO, rBlkCnt);
                if (rBlkCnt <= 0) rBlkCnt = 1;
                int64_t rBf = Ops::Base::CeilDiv(R, rBlkCnt);
                AdjustGroupCoreUsage(rUbFactor, rBlkCnt, R, aO, platInfo.coreNum, dSize, ubAvail, platInfo.cacheLineSize);
                rBf = Ops::Base::CeilDiv(R, rBlkCnt);
                td.rBlkCnt = rBlkCnt;
                td.rBlkFactor = rBf;
            } else {
                // Normal template via A-axis multi-core
                isGroup = false;
                aBlkFactor = Ops::Base::CeilDiv(A, platInfo.coreNum);
                aBlkFactor = Ops::Base::CeilAlign(aBlkFactor, blockPerDtype > 0 ? blockPerDtype : 1);
                aBlkFactor = std::max(aBlkFactor, aI);
                usedCoreNum = Ops::Base::CeilDiv(A, aBlkFactor);
            }
        } else {
            // R can be loaded once
            rUbFactor = R;
            int64_t aINew = SolveAFactorNew(R, dSize, ubAvail);
            aINew = Ops::Base::FloorAlign(aINew, blockPerDtype > 0 ? blockPerDtype : 1);
            if (aINew <= 0) aINew = aI;

            aBlkFactor = Ops::Base::CeilDiv(A, platInfo.coreNum);
            aBlkFactor = Ops::Base::CeilAlign(aBlkFactor, blockPerDtype > 0 ? blockPerDtype : 1);
            aBlkFactor = std::max(aBlkFactor, aI);
            usedCoreNum = Ops::Base::CeilDiv(A, aBlkFactor);

            if (usedCoreNum > platInfo.coreNum / kCoreUsageThresholdDiv) {
                // Normal template
                isGroup = false;
                aUbFactor = std::min(aBlkFactor, aINew);
            } else {
                int64_t aO = usedCoreNum;
                if (rUbFactor * aBlkFactor <= kMinUbCopySize / dSize) {
                    // Normal, data per core too small for group
                    isGroup = false;
                    aUbFactor = std::min(aBlkFactor, aINew);
                } else {
                    // Group template
                    isGroup = true;
                    int64_t rBlkCnt = platInfo.coreNum / aO;
                    rBlkCnt = std::min(R, rBlkCnt);
                    if (rBlkCnt <= 0) rBlkCnt = 1;
                    int64_t rBf = Ops::Base::CeilDiv(R, rBlkCnt);
                    AdjustGroupCoreUsage(rUbFactor, rBlkCnt, R, aO, platInfo.coreNum, dSize, ubAvail, platInfo.cacheLineSize);
                    rBf = Ops::Base::CeilDiv(R, rBlkCnt);
                    td.rBlkCnt = rBlkCnt;
                    td.rBlkFactor = rBf;
                }
            }
        }
    }

    // Set common fields
    if (!isGroup) {
        td.r = R;
        td.a = A;
        td.rUbFactor = rUbFactor;
        td.aUbFactor = aUbFactor;
        td.aUbFactorAlign = Ops::Base::CeilAlign(aUbFactor, blockPerDtype > 0 ? blockPerDtype : 1);
        td.aBlkFactor = (A == 1) ? 1 : aBlkFactor;
        td.preReduceUbSize = Ops::Base::CeilAlign(rUbFactor * aUbFactor * dSize, static_cast<int64_t>(platInfo.blockSize));
        td.postReduceUbSize = Ops::Base::CeilAlign(aUbFactor * dSize, static_cast<int64_t>(platInfo.blockSize));
        td.tmpBufUbSize = Ops::Base::CeilAlign(rUbFactor * aUbFactor * kFp32Size, static_cast<int64_t>(platInfo.blockSize));
        td.cacheBufUbSize = kCacheBufUbSize;
        td.momentum = shapeInfo.momentum;
        td.epsilon = shapeInfo.epsilon;

        OP_CHECK_IF(td.rUbFactor <= 0 || td.aUbFactor <= 0 || td.aBlkFactor <= 0,
            OP_LOGE(context, "Normal tiling param invalid: rUF=%lld aUF=%lld aBF=%lld",
                static_cast<long long>(td.rUbFactor),
                static_cast<long long>(td.aUbFactor),
                static_cast<long long>(td.aBlkFactor)),
            return ge::GRAPH_FAILED);

        // Set usedCoreNum for BlockDim
        if (A == 1) {
            usedCoreNum = Ops::Base::CeilDiv(R, aBlkFactor > 0 ? aBlkFactor : 1);
        }
        if (usedCoreNum <= 0) usedCoreNum = 1;
    } else {
        td.r = R;
        td.a = A;
        td.rUbFactor = rUbFactor;
        td.aUbFactor = aUbFactor;
        td.aUbFactorAlign = Ops::Base::CeilAlign(aUbFactor, blockPerDtype > 0 ? blockPerDtype : 1);
        td.preReduceUbSize = Ops::Base::CeilAlign(rUbFactor * aUbFactor * dSize, static_cast<int64_t>(platInfo.blockSize));
        td.postReduceUbSize = Ops::Base::CeilAlign(aUbFactor * dSize, static_cast<int64_t>(platInfo.blockSize));
        td.tmpBufUbSize = Ops::Base::CeilAlign(rUbFactor * aUbFactor * kFp32Size, static_cast<int64_t>(platInfo.blockSize));
        td.cacheBufUbSize = kCacheBufUbSize;
        td.momentum = shapeInfo.momentum;
        td.epsilon = shapeInfo.epsilon;

        OP_CHECK_IF(td.rUbFactor <= 0 || td.aUbFactor <= 0 || td.rBlkFactor <= 0 || td.rBlkCnt <= 0,
            OP_LOGE(context, "Group tiling param invalid: rUF=%lld aUF=%lld rBF=%lld rBC=%lld",
                static_cast<long long>(td.rUbFactor),
                static_cast<long long>(td.aUbFactor),
                static_cast<long long>(td.rBlkFactor),
                static_cast<long long>(td.rBlkCnt)),
            return ge::GRAPH_FAILED);

        usedCoreNum = td.rBlkCnt * Ops::Base::CeilDiv(A, aUbFactor > 0 ? aUbFactor : 1);
        if (usedCoreNum <= 0) usedCoreNum = 1;
    }

    context->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

// ========================================================================
// 4. SetAndPrintTilingData
// ========================================================================
static void LogTilingData(gert::TilingContext* context, bool isGroup,
    const SyncBatchNormGatherStatsWithCountsTilingData& td)
{
    if (!isGroup) {
        OP_LOGI(context, "TilingNormal: r=%lld a=%lld rUF=%lld aUF=%lld aUFA=%lld aBF=%lld "
            "preUb=%lld postUb=%lld tmpUb=%lld cacheUb=%lld momentum=%f epsilon=%f",
            static_cast<long long>(td.r), static_cast<long long>(td.a),
            static_cast<long long>(td.rUbFactor), static_cast<long long>(td.aUbFactor),
            static_cast<long long>(td.aUbFactorAlign), static_cast<long long>(td.aBlkFactor),
            static_cast<long long>(td.preReduceUbSize), static_cast<long long>(td.postReduceUbSize),
            static_cast<long long>(td.tmpBufUbSize), static_cast<long long>(td.cacheBufUbSize),
            static_cast<double>(td.momentum), static_cast<double>(td.epsilon));
    } else {
        OP_LOGI(context, "TilingGroup: r=%lld a=%lld rUF=%lld aUF=%lld aUFA=%lld rBC=%lld rBF=%lld "
            "preUb=%lld postUb=%lld tmpUb=%lld cacheUb=%lld momentum=%f epsilon=%f",
            static_cast<long long>(td.r), static_cast<long long>(td.a),
            static_cast<long long>(td.rUbFactor), static_cast<long long>(td.aUbFactor),
            static_cast<long long>(td.aUbFactorAlign), static_cast<long long>(td.rBlkCnt),
            static_cast<long long>(td.rBlkFactor),
            static_cast<long long>(td.preReduceUbSize), static_cast<long long>(td.postReduceUbSize),
            static_cast<long long>(td.tmpBufUbSize), static_cast<long long>(td.cacheBufUbSize),
            static_cast<double>(td.momentum), static_cast<double>(td.epsilon));
    }
}

// ========================================================================
// 5. SetWorkspaceSize
// ========================================================================
static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, bool isGroup,
    int64_t rBlkCnt, int64_t a, uint64_t cacheLineSize)
{
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    if (isGroup) {
        int64_t aAlign = Ops::Base::CeilAlign(a, static_cast<int64_t>(cacheLineSize) / kFp32Size);
        ws[0] = static_cast<size_t>(rBlkCnt * aAlign * kFp32Size);
    } else {
        ws[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

// ========================================================================
// Main tiling entry
// ========================================================================
static ge::graphStatus SyncBatchNormGatherStatsWithCountsTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    PlatformInfo platInfo;
    OP_CHECK_IF(GetPlatformInfo(context, platInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    // 2. Get shape and attr info
    ShapeAttrsInfo shapeInfo;
    OP_CHECK_IF(GetShapeAttrsInfo(context, shapeInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo failed"), return ge::GRAPH_FAILED);

    // 3. Calculate tiling info
    bool isGroup = false;
    bool isRA = false;
    SyncBatchNormGatherStatsWithCountsTilingData td;

    OP_CHECK_IF(CalcTilingInfo(context, platInfo, shapeInfo, isGroup, isRA, td) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalcTilingInfo failed"), return ge::GRAPH_FAILED);

    // 4. Set and log tiling data
    auto* tiling = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SyncBatchNormGatherStatsWithCountsTilingData), 0,
        sizeof(SyncBatchNormGatherStatsWithCountsTilingData)) != EOK,
        OP_LOGE(context, "memset tiling data failed"), return ge::GRAPH_FAILED);
    *tiling = td;
    LogTilingData(context, isGroup, td);

    OP_CHECK_IF(SetWorkspaceSize(context, isGroup, td.rBlkCnt, shapeInfo.a, platInfo.cacheLineSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);

    // 5. Set tiling key: encode isGroup << 1 | isRA
    uint64_t tilingKey = (static_cast<uint64_t>(isGroup) << 1) | static_cast<uint64_t>(isRA);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

// ========================================================================
// Tiling parse (no static tiling needed)
// ========================================================================
static ge::graphStatus TilingParseForSyncBatchNormGatherStatsWithCounts(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// ========================================================================
// Registration
// ========================================================================
IMPL_OP_OPTILING(SyncBatchNormGatherStatsWithCounts)
    .Tiling(SyncBatchNormGatherStatsWithCountsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsWithCountsCompileInfo>(
        TilingParseForSyncBatchNormGatherStatsWithCounts);

} // namespace optiling

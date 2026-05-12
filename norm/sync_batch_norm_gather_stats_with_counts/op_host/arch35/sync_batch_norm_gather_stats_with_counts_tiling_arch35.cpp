/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_arch35.cpp
 * \brief SyncBatchNormGatherStatsWithCounts tiling strategy for arch35
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "sync_batch_norm_gather_stats_with_counts_tiling_arch35.h"
#include "../op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_data.h"
#include "../op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_key.h"

namespace optiling {

// 单次UB搬运最少数据量 (2KB)
constexpr int64_t MIN_DATA_PER_UB = 2048;
// invert_std_all double buffer
constexpr int64_t DB = 2;

// ============================================================================
struct TilingParams {
    bool isGroup = false;
    bool isRA = true;
    int64_t r = 0, a = 0;
    int64_t rUbFactor = 0, aUbFactor = 0;
    int64_t aBlkFactor = 0;
    int64_t rBlkCnt = 0, rBlkFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t preReduceUbSize = 0, postReduceUbSize = 0;
    int64_t tmpBufUbSize = 0;
    int64_t rLoopCnt = 0;
};

// ============================================================================
// GetPlatformInfo
// ============================================================================
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
                                       uint64_t& ubSize, int64_t& coreNum,
                                       uint64_t& cacheLineSize, uint64_t& blockSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    cacheLineSize = Ops::Base::GetCacheLineSize(context);
    OP_CHECK_IF(cacheLineSize == 0, OP_LOGE(context, "cacheLineSize is 0"), return ge::GRAPH_FAILED);

    blockSize = static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context));
    OP_CHECK_IF(blockSize == 0, OP_LOGE(context, "blockSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// ValidateAndFusedShapes
// ============================================================================
static ge::graphStatus ValidateAndFusedShapes(gert::TilingContext* context,
                                              int64_t& r, int64_t& a)
{
    auto inputMeanAll = context->GetInputShape(0);
    auto shapePreReduce = Ops::NN::OpTiling::EnsureNotScalar(inputMeanAll->GetStorageShape());
    int64_t rank = static_cast<int64_t>(shapePreReduce.GetDimNum());
    OP_CHECK_IF(rank < 1, OP_LOGE(context, "input rank must >= 1"), return ge::GRAPH_FAILED);

    r = shapePreReduce.GetDim(0);
    int64_t aPre = static_cast<int64_t>(shapePreReduce.GetShapeSize()) / r;
    OP_CHECK_IF(r <= 0 || aPre <= 0, OP_LOGE(context, "invalid preReduce shape"), return ge::GRAPH_FAILED);

    for (int i = 1; i <= 3; i++) {
        auto inputShapeI = context->GetInputShape(i);
        gert::Shape shapeI = Ops::NN::OpTiling::EnsureNotScalar(inputShapeI->GetStorageShape());
        int64_t rI = shapeI.GetDim(0);
        int64_t aI = static_cast<int64_t>(shapeI.GetShapeSize()) / rI;
        OP_CHECK_IF(rI != r || aI != aPre,
                    OP_LOGE(context, "preReduceIn[%d] shape mismatch", i), return ge::GRAPH_FAILED);
    }

    auto inputCountSum = context->GetInputShape(4);
    auto shapePost = Ops::NN::OpTiling::EnsureNotScalar(inputCountSum->GetStorageShape());
    int64_t aPost = static_cast<int64_t>(shapePost.GetShapeSize());
    auto inputRunVar = context->GetInputShape(5);
    auto shapePost2 = Ops::NN::OpTiling::EnsureNotScalar(inputRunVar->GetStorageShape());
    OP_CHECK_IF(aPost != static_cast<int64_t>(shapePost2.GetShapeSize()),
                OP_LOGE(context, "postReduceIn shapes mismatch"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aPre != aPost, OP_LOGE(context, "A-axis mismatch"), return ge::GRAPH_FAILED);

    a = aPre;
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// GetShapeAttrsInfo
// ============================================================================
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
                                         int64_t& r, int64_t& a,
                                         ge::DataType& dataType,
                                         float& momentum, float& epsilon)
{
    for (int i = 0; i < 6; i++) {
        auto inputShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    }

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0,
                OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);

    momentum = 0.01f;
    epsilon = 0.00001f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* mPtr = attrs->GetFloat(0);
        if (mPtr != nullptr) { momentum = *mPtr; }
        const float* ePtr = attrs->GetFloat(1);
        if (ePtr != nullptr) { epsilon = *ePtr; }
    }

    OP_CHECK_IF(ValidateAndFusedShapes(context, r, a) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ValidateAndFusedShapes error"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// GroupDynamicAdjust
// ============================================================================
static void GroupDynamicAdjust(int64_t r, int64_t coreNum, int64_t ao,
                               int64_t ai, int64_t dtypeSize, TilingParams& params)
{
    if (params.usedCoreNum > coreNum / 2) return;
    int64_t riMin = std::max(static_cast<int64_t>(1), MIN_DATA_PER_UB / (ai * dtypeSize));
    int64_t maxBC = coreNum / ao;
    for (int64_t cand = params.rBlkCnt + 1; cand <= maxBC; cand++) {
        int64_t candRi = Ops::Base::CeilDiv(r, cand);
        if (candRi < riMin) break;
        if (cand * ao > coreNum) break;
        params.rBlkCnt = cand;
        params.rUbFactor = candRi;
        params.rBlkFactor = candRi;
        params.usedCoreNum = ao * cand;
    }
}

// ============================================================================
// CalcCacheBuf — 计算缓存树大小
// ============================================================================
static int64_t CalcCacheBufSize(int64_t rLoopCnt)
{
    // rLoopCnt >= 4 时需要UB间二分累加，cacheBuf = 16KB；否则为0
    if (rLoopCnt >= 4) {
        return SYNC_BN_GATHER_CACHE_BUF_SIZE;
    }
    return 0;
}

// ============================================================================
// CalcSceneOne — 场景一 A != 1
//   UB约束 (设计文档 3.2):
//     invert_std_all: ai*ri*dsz*DB  (DB=2)
//     mean_all+mean_bc: ai*ri*dsz*2
//     tmpBuf(2份): ai*ri*sizeof(float)*2
//     reduceOut: ai*2*dsz
//     sum <= ubAvailable = ubSize - cacheBuf
// ============================================================================
static ge::graphStatus CalcSceneOne(int64_t r, int64_t a, int64_t coreNum,
                                    int64_t ubAvail, int64_t dtypeSize,
                                    int64_t blockSizeElems, int64_t cacheLineElems,
                                    uint64_t blockSize, TilingParams& params)
{
    params.isRA = true;

    int64_t ai = std::min(a, cacheLineElems);
    ai = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(ai), static_cast<uint64_t>(blockSizeElems)));

    // 优化后的UB占用公式:
    //   invert_std(DB) + mean+mean_bc + tmpBuf(2份) + reduceOut
    int64_t fixedCost = ai * 2 * dtypeSize;                              // reduceOut
    int64_t varCostPerRi = ai * (DB * dtypeSize                              // invert_std(DB)
                                  + 2 * dtypeSize                             // mean_all + mean_bc
                                  + 2 * static_cast<int64_t>(sizeof(float))); // tmpBuf × 2
    int64_t ri = std::max(static_cast<int64_t>(1), (ubAvail - fixedCost) / varCostPerRi);

    if (ri >= r) {
        // Case 2: ri >= R, R轴可一次UB全载
        params.rUbFactor = r;
        int64_t aiNewVarCost = r * (DB * dtypeSize + 2 * dtypeSize
                                     + 2 * static_cast<int64_t>(sizeof(float)));
        int64_t aiNewFixedCost = 2 * dtypeSize;
        int64_t aiNew = ubAvail / (aiNewVarCost + aiNewFixedCost);
        aiNew = std::max(ai, aiNew);
        aiNew = static_cast<int64_t>(Ops::Base::FloorAlign(
            static_cast<uint64_t>(aiNew), static_cast<uint64_t>(blockSizeElems)));
        aiNew = std::max(aiNew, static_cast<int64_t>(1));

        int64_t aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
        aBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
            static_cast<uint64_t>(aBlkFactor), static_cast<uint64_t>(blockSizeElems)));
        aBlkFactor = std::max(aBlkFactor, ai);
        params.aBlkFactor = aBlkFactor;
        params.usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);

        int64_t minDataPerCore = MIN_DATA_PER_UB / dtypeSize;
        if (params.usedCoreNum > coreNum / 2) {
            params.isGroup = false;
            params.aUbFactor = std::min(aBlkFactor, aiNew);
        } else if (params.rUbFactor * aBlkFactor <= minDataPerCore) {
            params.isGroup = false;
            params.aUbFactor = std::min(aBlkFactor, aiNew);
        } else {
            params.isGroup = true;
            int64_t ao = params.usedCoreNum;
            int64_t rBlkCnt = coreNum / ao;
            rBlkCnt = std::min(Ops::Base::CeilDiv(r, aiNew), rBlkCnt);
            params.rBlkCnt = rBlkCnt;
            params.rBlkFactor = Ops::Base::CeilDiv(r, rBlkCnt);
            params.usedCoreNum = ao * rBlkCnt;
            GroupDynamicAdjust(r, coreNum, ao, ai, dtypeSize, params);
            params.aUbFactor = std::min(params.rBlkFactor, aiNew);
        }
    } else {
        // Case 1: ri < R
        params.rUbFactor = ri;
        params.aUbFactor = ai;

        int64_t ro = Ops::Base::CeilDiv(r, ri);
        int64_t ao = Ops::Base::CeilDiv(a, ai);

        if (ao <= coreNum / 2) {
            params.isGroup = true;
            int64_t rBlkCnt = coreNum / ao;
            rBlkCnt = std::min(ro, rBlkCnt);
            params.rBlkCnt = rBlkCnt;
            params.rBlkFactor = Ops::Base::CeilDiv(r, rBlkCnt);
            params.usedCoreNum = ao * rBlkCnt;
            GroupDynamicAdjust(r, coreNum, ao, ai, dtypeSize, params);
        } else {
            params.isGroup = false;
            int64_t aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
            aBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
                static_cast<uint64_t>(aBlkFactor), static_cast<uint64_t>(blockSizeElems)));
            aBlkFactor = std::max(aBlkFactor, ai);
            params.aBlkFactor = aBlkFactor;
            params.usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);
        }
    }

    params.preReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * params.aUbFactor * dtypeSize), blockSize));
    params.postReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.aUbFactor * dtypeSize), blockSize));
    params.tmpBufUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * params.aUbFactor * static_cast<int64_t>(sizeof(float))),
        blockSize));
    // normal模板下 R 轴循环次数
    params.rLoopCnt = Ops::Base::CeilDiv(r, params.rUbFactor);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CalcSceneTwo — 场景二 A == 1
// ============================================================================
static ge::graphStatus CalcSceneTwo(int64_t r, int64_t coreNum,
                                    int64_t ubAvail, int64_t dtypeSize,
                                    int64_t cacheLineElems, uint64_t blockSize,
                                    TilingParams& params)
{
    params.isRA = false;

    int64_t alignedChunk = static_cast<int64_t>(blockSize);
    // invert_std(DB) + mean+mean_bc + tmpBuf(2) + reduceOut(2 blocks)
    int64_t riVarCost = DB * dtypeSize + 2 * dtypeSize + 2 * static_cast<int64_t>(sizeof(float));
    int64_t riMax = (ubAvail - 2 * alignedChunk) / riVarCost;
    int64_t ri = std::max(static_cast<int64_t>(1), riMax);
    ri = static_cast<int64_t>(Ops::Base::FloorAlign(
        static_cast<uint64_t>(ri), static_cast<uint64_t>(cacheLineElems)));
    ri = std::max(ri, static_cast<int64_t>(1));

    int64_t rBlkFactor = Ops::Base::CeilDiv(r, coreNum);
    rBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(rBlkFactor), static_cast<uint64_t>(cacheLineElems)));
    rBlkFactor = std::max(rBlkFactor, MIN_DATA_PER_UB / dtypeSize);
    rBlkFactor = std::min(rBlkFactor, r);

    params.rBlkFactor = rBlkFactor;
    params.rUbFactor = std::min(rBlkFactor, ri);
    params.usedCoreNum = Ops::Base::CeilDiv(r, rBlkFactor);
    params.aUbFactor = 1;
    params.aBlkFactor = 1;
    params.isGroup = (params.usedCoreNum > 1);
    if (params.isGroup) { params.rBlkCnt = params.usedCoreNum; }

    params.preReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * dtypeSize), blockSize));
    params.postReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(dtypeSize), blockSize));
    params.tmpBufUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * static_cast<int64_t>(sizeof(float))), blockSize));
    params.rLoopCnt = Ops::Base::CeilDiv(r, params.rUbFactor);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// SetWorkspaceSize
// ============================================================================
static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context,
                                        const TilingParams& params,
                                        uint64_t cacheLineSize)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    if (params.isGroup) {
        int64_t aAlign = static_cast<int64_t>(Ops::Base::CeilAlign(
            static_cast<uint64_t>(params.a),
            cacheLineSize / static_cast<uint64_t>(sizeof(float))));
        currentWorkspace[0] = static_cast<size_t>(params.rBlkCnt * aAlign) * sizeof(float);
    } else {
        currentWorkspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// SetAndPrintTilingData
// ============================================================================
template <typename TData>
static void FillCommon(TData* t, const TilingParams& p, float momentum, float epsilon,
                       int64_t aUbFactorAlign, int64_t cacheBufUbSize)
{
    t->r = p.r; t->a = p.a;
    t->rUbFactor = p.rUbFactor; t->aUbFactor = p.aUbFactor;
    t->aUbFactorAlign = aUbFactorAlign;
    t->preReduceUbSize = p.preReduceUbSize;
    t->postReduceUbSize = p.postReduceUbSize;
    t->tmpBufUbSize = p.tmpBufUbSize;
    t->cacheBufUbSize = cacheBufUbSize;
    t->momentum = momentum; t->epsilon = epsilon;
}

static ge::graphStatus SetAndPrintTilingData(gert::TilingContext* context,
                                             const TilingParams& params,
                                             float momentum, float epsilon,
                                             int64_t aUbFactorAlign,
                                             int64_t cacheBufUbSize)
{
    if (params.isGroup) {
        auto* t = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingDataGroup>();
        OP_CHECK_NULL_WITH_CONTEXT(context, t);
        OP_CHECK_IF(memset_s(t, sizeof(*t), 0, sizeof(*t)) != EOK,
                    OP_LOGE(context, "memset_s error"), return ge::GRAPH_FAILED);
        FillCommon(t, params, momentum, epsilon, aUbFactorAlign, cacheBufUbSize);
        t->rBlkCnt = params.rBlkCnt;
        t->rBlkFactor = params.rBlkFactor;
        OP_LOGI(context, "TilingData[Group]: r=%ld a=%ld rUF=%ld aUF=%ld align=%ld "
                "rBC=%ld rBF=%ld pre=%ld pos=%ld tmp=%ld cache=%ld m=%f eps=%f cores=%ld",
                t->r, t->a, t->rUbFactor, t->aUbFactor, aUbFactorAlign,
                t->rBlkCnt, t->rBlkFactor, t->preReduceUbSize, t->postReduceUbSize,
                t->tmpBufUbSize, t->cacheBufUbSize,
                t->momentum, t->epsilon, params.usedCoreNum);
    } else {
        auto* t = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingDataNormal>();
        OP_CHECK_NULL_WITH_CONTEXT(context, t);
        OP_CHECK_IF(memset_s(t, sizeof(*t), 0, sizeof(*t)) != EOK,
                    OP_LOGE(context, "memset_s error"), return ge::GRAPH_FAILED);
        FillCommon(t, params, momentum, epsilon, aUbFactorAlign, cacheBufUbSize);
        t->aBlkFactor = params.aBlkFactor;
        OP_LOGI(context, "TilingData[Normal]: r=%ld a=%ld rUF=%ld aUF=%ld align=%ld "
                "aBF=%ld pre=%ld pos=%ld tmp=%ld cache=%ld m=%f eps=%f cores=%ld",
                t->r, t->a, t->rUbFactor, t->aUbFactor, aUbFactorAlign,
                t->aBlkFactor, t->preReduceUbSize, t->postReduceUbSize,
                t->tmpBufUbSize, t->cacheBufUbSize,
                t->momentum, t->epsilon, params.usedCoreNum);
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CalcTilingInfo
// ============================================================================
static ge::graphStatus CalcTilingInfo(gert::TilingContext* context,
                                      int64_t r, int64_t a, int64_t dtypeSize,
                                      int64_t coreNum, int64_t ubAvail,
                                      int64_t cacheLineElems, int64_t blockSizeElems,
                                      uint64_t blockSize, TilingParams& params)
{
    params.r = r; params.a = a;
    if (a != 1) {
        return CalcSceneOne(r, a, coreNum, ubAvail, dtypeSize, blockSizeElems, cacheLineElems, blockSize, params);
    }
    return CalcSceneTwo(r, coreNum, ubAvail, dtypeSize, cacheLineElems, blockSize, params);
}

// ============================================================================
// SyncBatchNormGatherStatsWithCountsTilingFunc: tiling主入口
// ============================================================================
static ge::graphStatus SyncBatchNormGatherStatsWithCountsTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize; int64_t coreNum;
    uint64_t cacheLineSize; uint64_t blockSize;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum, cacheLineSize, blockSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t r; int64_t a;
    ge::DataType dataType; float momentum; float epsilon;
    OP_CHECK_IF(GetShapeAttrsInfo(context, r, a, dataType, momentum, epsilon) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
    int64_t cacheLineElems = static_cast<int64_t>(cacheLineSize) / dtypeSize;
    int64_t blockSizeElems = static_cast<int64_t>(blockSize) / dtypeSize;

    // cacheBuf = 16KB, 从UB可用空间中扣除
    int64_t ubAvail = static_cast<int64_t>(ubSize) - static_cast<int64_t>(SYNC_BN_GATHER_CACHE_BUF_SIZE);

    TilingParams params;
    OP_CHECK_IF(CalcTilingInfo(context, r, a, dtypeSize, coreNum, ubAvail,
                                cacheLineElems, blockSizeElems, blockSize, params) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CalcTilingInfo error"), return ge::GRAPH_FAILED);

    // 根据 rLoopCnt 确定是否使能二分累加 (§3.3.1)
    int64_t cacheBufUbSize = CalcCacheBufSize(params.rLoopCnt);
    if (cacheBufUbSize == 0) {
        // 不需要二分时，UB可用空间应加回cacheBuf，可能需要重新计算
        // 但此时rLoopCnt < 4, preReduceIn不需要DB，重新计算
        // 简化处理：不需要UB间二分时，cacheBuf=0且preReduceIn不使用DB
        // 当前方案总是预留cacheBuf空间，cacheBuf=0时空间更宽松，沿用原切分即可
    }

    int64_t aUbFactorAlign = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.aUbFactor),
        blockSize / static_cast<uint64_t>(sizeof(float))));

    OP_CHECK_IF(SetWorkspaceSize(context, params, cacheLineSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(SetAndPrintTilingData(context, params, momentum, epsilon,
                                       aUbFactorAlign, cacheBufUbSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetAndPrintTilingData error"), return ge::GRAPH_FAILED);

    context->SetBlockDim(static_cast<uint32_t>(params.usedCoreNum));
    uint64_t tilingKey = GET_TPL_TILING_KEY(
        static_cast<uint32_t>(params.isGroup ? 1 : 0),
        static_cast<uint32_t>(params.isRA ? 1 : 0));
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// TilingParse
// ============================================================================
static ge::graphStatus TilingParseForSyncBatchNormGatherStatsWithCounts(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SyncBatchNormGatherStatsWithCounts)
    .Tiling(SyncBatchNormGatherStatsWithCountsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsWithCountsCompileInfo>(TilingParseForSyncBatchNormGatherStatsWithCounts);

}  // namespace optiling

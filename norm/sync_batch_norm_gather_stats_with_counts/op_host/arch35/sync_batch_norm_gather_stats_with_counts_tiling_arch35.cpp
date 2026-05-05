/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_arch35.cpp
 * \brief SyncBatchNormGatherStatsWithCounts tiling strategy for arch35
 *
 * 支持两类模板:
 *   - normal: 仅A轴做多核切分，每核独立处理完整R轴
 *   - group:  A轴和R轴共同做多核切分，核间通过workspace做二次reduce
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

// 固定16KB，二分累加缓存
constexpr uint64_t CACHE_BUF_SIZE = 16384;
// 单次UB搬运最少数据量 (2KB)
constexpr int64_t MIN_DATA_PER_UB = 2048;

// ============================================================================
// 内部参数结构体
// ============================================================================
struct TilingParams {
    bool isGroup = false;
    bool isRA = true;
    int64_t r = 0;
    int64_t a = 0;
    int64_t rUbFactor = 0;
    int64_t aUbFactor = 0;
    int64_t aBlkFactor = 0;
    int64_t rBlkCnt = 0;
    int64_t rBlkFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t preReduceUbSize = 0;
    int64_t posReduceUbSize = 0;
    int64_t cacheReduceUbSize = 0;
};

// ============================================================================
// GetPlatformInfo: 获取平台硬件信息
// ============================================================================
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
                                       uint64_t& ubSize,
                                       int64_t& coreNum,
                                       uint64_t& cacheLineSize,
                                       uint64_t& blockSize)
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
// ValidateAndFusedShapes: 校验shape一致性并合轴
// ============================================================================
static ge::graphStatus ValidateAndFusedShapes(gert::TilingContext* context,
                                              int64_t& r,
                                              int64_t& a)
{
    // 合轴: [0]轴为R轴(reduce轴)，其他轴合并为A轴
    auto inputMeanAll = context->GetInputShape(0);
    auto shapePreReduce = Ops::NN::OpTiling::EnsureNotScalar(inputMeanAll->GetStorageShape());
    int64_t rank = static_cast<int64_t>(shapePreReduce.GetDimNum());
    OP_CHECK_IF(rank < 1, OP_LOGE(context, "input rank must >= 1"), return ge::GRAPH_FAILED);

    r = shapePreReduce.GetDim(0);
    int64_t aPre = static_cast<int64_t>(shapePreReduce.GetShapeSize()) / r;
    OP_CHECK_IF(r <= 0 || aPre <= 0, OP_LOGE(context, "invalid preReduce shape: r=%ld a=%ld", r, aPre),
                return ge::GRAPH_FAILED);

    // 校验4路preReduceIn的shape一致: mean_all(0), inv_std_all(1), count_all(2), mean_broadcast(3)
    for (int i = 1; i <= 3; i++) {
        auto inputShapeI = context->GetInputShape(i);
        auto shapeI = Ops::NN::OpTiling::EnsureNotScalar(inputShapeI->GetStorageShape());
        int64_t rI = shapeI.GetDim(0);
        int64_t aI = static_cast<int64_t>(shapeI.GetShapeSize()) / rI;
        OP_CHECK_IF(rI != r || aI != aPre,
                    OP_LOGE(context, "preReduceIn[%d] shape mismatch: (%ld,%ld) vs (%ld,%ld)", i, rI, aI, r, aPre),
                    return ge::GRAPH_FAILED);
    }

    // 校验2路postReduceIn的shape一致: count_sum(4), running_var(5)
    auto inputCountSum = context->GetInputShape(4);
    auto shapePost = Ops::NN::OpTiling::EnsureNotScalar(inputCountSum->GetStorageShape());
    int64_t aPost = static_cast<int64_t>(shapePost.GetShapeSize());
    inputCountSum = context->GetInputShape(5);
    auto shapePost2 = Ops::NN::OpTiling::EnsureNotScalar(inputCountSum->GetStorageShape());
    OP_CHECK_IF(aPost != static_cast<int64_t>(shapePost2.GetShapeSize()),
                OP_LOGE(context, "postReduceIn shapes mismatch"), return ge::GRAPH_FAILED);

    // 合轴后A轴必须一致: preReduce的A == postReduce的A
    OP_CHECK_IF(aPre != aPost, OP_LOGE(context, "A-axis mismatch: preReduce A=%ld vs postReduce A=%ld", aPre, aPost),
                return ge::GRAPH_FAILED);

    a = aPre;
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// GetShapeAttrsInfo: 获取shape/attr信息，完成合轴和校验
// ============================================================================
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
                                         int64_t& r,
                                         int64_t& a,
                                         ge::DataType& dataType,
                                         float& momentum,
                                         float& epsilon)
{
    // 校验6路输入shape非空
    for (int i = 0; i < 6; i++) {
        auto inputShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    }

    // 校验dtype: 仅支持 fp32 / fp16 / bf16
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0,
                OP_LOGE(context, "unsupported dtype, only fp32/fp16/bf16 supported"),
                return ge::GRAPH_FAILED);

    // 获取momentum和epsilon属性（带默认值）
    // REG_OP中属性定义顺序: momentum(index=0), epsilon(index=1)
    momentum = 0.01f;
    epsilon = 0.00001f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* momentumPtr = attrs->GetFloat(0);
        if (momentumPtr != nullptr) { momentum = *momentumPtr; }
        const float* epsilonPtr = attrs->GetFloat(1);
        if (epsilonPtr != nullptr) { epsilon = *epsilonPtr; }
    }

    // 校验shape一致性并合轴
    OP_CHECK_IF(ValidateAndFusedShapes(context, r, a) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ValidateAndFusedShapes error"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CalcSceneOne: 场景一 A != 1 的tiling计算
// ============================================================================
static ge::graphStatus CalcSceneOne(int64_t r,
                                    int64_t a,
                                    int64_t coreNum,
                                    int64_t ubAvailable,
                                    int64_t dtypeSize,
                                    int64_t blockSizeElems,
                                    int64_t cacheLineElems,
                                    TilingParams& params)
{
    params.isRA = true;

    // Step 1: 计算 a.i (A轴最小UB切分因子)
    int64_t ai = std::min(a, cacheLineElems);
    ai = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(ai), static_cast<uint64_t>(blockSizeElems)));

    // Step 2: 计算 r.i (R轴UB切分因子)，满足UB约束:
    //   ai * ri * 4 * sizeof(D_T)     -- preReduceIn: 4路输入 (mean_all, inv_std_all, count_all, mean_broadcast)
    // + ai * 2 * sizeof(D_T)          -- postReduceIn: 2路输入 (count_sum, running_var)
    // + ai * ri * sizeof(float)       -- 中间计算buffer (float32)
    // + ai * 2 * sizeof(D_T)          -- reduceOut: 2路输出 (invert_std, running_var_update)
    // <= ubAvailable
    int64_t fixedCost = ai * 4 * dtypeSize;                                       // postReduceIn + reduceOut
    int64_t varCostPerRi = ai * (4 * dtypeSize + static_cast<int64_t>(sizeof(float)));  // preReduceIn + buffer
    int64_t ri = std::max(static_cast<int64_t>(1),
                          (ubAvailable - fixedCost) / varCostPerRi);

    if (ri >= r) {
        // ===== 情况1: r.i >= R, R轴可一次UB全载，走normal模板 =====
        params.isGroup = false;
        params.rUbFactor = r;

        // 用 r.i = R 代入约束公式，计算 a.i.new (UB内A轴最大的切分因子)
        // aiNew * (R * 4 * sizeof(D_T) + 4 * sizeof(D_T) + R * sizeof(float)) <= ubAvailable
        int64_t aiNewVarCost = r * (4 * dtypeSize + static_cast<int64_t>(sizeof(float)));
        int64_t aiNewFixedCost = 4 * dtypeSize;
        int64_t aiNew = ubAvailable / (aiNewVarCost + aiNewFixedCost);
        aiNew = std::max(ai, aiNew);
        // FloorAlign保证不越界 (不能CeilAlign)
        aiNew = static_cast<int64_t>(Ops::Base::FloorAlign(
            static_cast<uint64_t>(aiNew), static_cast<uint64_t>(blockSizeElems)));
        aiNew = std::max(aiNew, static_cast<int64_t>(1));

        // A轴多核切分 (使用 a.i, 不是 a.i.new)
        int64_t aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
        aBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
            static_cast<uint64_t>(aBlkFactor), static_cast<uint64_t>(blockSizeElems)));
        aBlkFactor = std::max(aBlkFactor, ai);
        params.aBlkFactor = aBlkFactor;
        params.usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);

        // A轴UB切分 (使用 a.i.new)
        params.aUbFactor = std::min(aBlkFactor, aiNew);

        // UB大小 (blockSize对齐)
        params.preReduceUbSize = params.rUbFactor * params.aUbFactor * dtypeSize;
        params.posReduceUbSize = params.aUbFactor * dtypeSize;
        params.cacheReduceUbSize = params.rUbFactor * params.aUbFactor * static_cast<int64_t>(sizeof(float));
    } else {
        // ===== 情况2: r.i < R, R轴较大，不能一次UB全载 =====
        params.rUbFactor = ri;
        params.aUbFactor = ai;

        int64_t ro = Ops::Base::CeilDiv(r, ri);
        int64_t ao = Ops::Base::CeilDiv(a, ai);

        if (ao <= coreNum / 2) {
            // ===== 情况2.1: a.o <= coreNum/2, A轴核数不够，走group模板 =====
            params.isGroup = true;
            int64_t rBlkCnt = coreNum / ao;
            rBlkCnt = std::min(ro, rBlkCnt);
            params.rBlkCnt = rBlkCnt;
            params.rBlkFactor = Ops::Base::CeilDiv(r, rBlkCnt);
            params.usedCoreNum = ao * rBlkCnt;

            // 动态调整: 若核利用率不足，减小rUbFactor以增加核数
            if (params.usedCoreNum <= coreNum / 2) {
                int64_t riMin = std::max(
                    static_cast<int64_t>(1),
                    MIN_DATA_PER_UB / (ai * dtypeSize));
                int64_t maxRBlkCnt = coreNum / ao;
                for (int64_t cand = rBlkCnt + 1; cand <= maxRBlkCnt; cand++) {
                    int64_t candRi = Ops::Base::CeilDiv(r, cand);
                    if (candRi < riMin) break;            // UB搬运量不足2KB
                    if (cand * ao > coreNum) break;        // 超总核数
                    params.rBlkCnt = cand;
                    params.rUbFactor = candRi;
                    params.rBlkFactor = candRi;
                    params.usedCoreNum = ao * cand;
                }
            }
        } else {
            // ===== 情况2.2: a.o > coreNum/2, A轴足够开多核，走normal模板 =====
            params.isGroup = false;
            int64_t aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
            aBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
                static_cast<uint64_t>(aBlkFactor), static_cast<uint64_t>(blockSizeElems)));
            aBlkFactor = std::max(aBlkFactor, ai);
            params.aBlkFactor = aBlkFactor;
            params.usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);
        }

        // UB大小 (blockSize对齐)
        params.preReduceUbSize = params.rUbFactor * params.aUbFactor * dtypeSize;
        params.posReduceUbSize = params.aUbFactor * dtypeSize;
        params.cacheReduceUbSize = params.rUbFactor * params.aUbFactor * static_cast<int64_t>(sizeof(float));
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CalcSceneTwo: 场景二 A == 1 的tiling计算
// ============================================================================
static ge::graphStatus CalcSceneTwo(int64_t r,
                                    int64_t a,
                                    int64_t coreNum,
                                    int64_t ubAvailable,
                                    int64_t dtypeSize,
                                    int64_t cacheLineElems,
                                    uint64_t blockSize,
                                    TilingParams& params)
{
    params.isRA = false;

    // UB约束:
    //   ri * 4 * sizeof(D_T)    -- preReduceIn: 4路输入
    // + 2 * blockSize            -- postReduceIn: 2路输入 (blockSize对齐)
    // + ri * sizeof(float)      -- 中间计算buffer
    // + 2 * blockSize            -- reduceOut: 2路输出 (blockSize对齐)
    // <= ubAvailable
    // 其中 blockSize = GetUbBlockSize()
    int64_t alignedChunk = static_cast<int64_t>(blockSize);
    int64_t riVarCost = 4 * dtypeSize + static_cast<int64_t>(sizeof(float));
    int64_t riMax = (ubAvailable - 4 * alignedChunk) / riVarCost;
    int64_t ri = std::max(static_cast<int64_t>(1), riMax);
    ri = static_cast<int64_t>(Ops::Base::FloorAlign(
        static_cast<uint64_t>(ri), static_cast<uint64_t>(cacheLineElems)));
    ri = std::max(ri, static_cast<int64_t>(1));

    // R轴多核切分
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
    if (params.isGroup) {
        params.rBlkCnt = params.usedCoreNum;
    }

    // UB大小 (blockSize对齐)
    params.preReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * params.aUbFactor * dtypeSize),
        blockSize));
    params.posReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.aUbFactor * dtypeSize),
        blockSize));
    params.cacheReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * params.aUbFactor * static_cast<int64_t>(sizeof(float))),
        blockSize));

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// SetWorkspaceSize: 计算workspace大小
// Group模板: workspace = rBlkCnt * Aalign * sizeof(float)
//   其中 Aalign = CeilAlign(A, cacheLineSize/sizeof(float)), 减少多核写冲突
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
// SetAndPrintTilingData: 填充tiling data并打印日志
// ============================================================================
static ge::graphStatus SetAndPrintTilingData(gert::TilingContext* context,
                                             const TilingParams& params,
                                             float momentum,
                                             float epsilon,
                                             int64_t aUbFactorAlign)
{
    if (params.isGroup) {
        auto* tiling = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingDataGroup>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(memset_s(tiling, sizeof(SyncBatchNormGatherStatsWithCountsTilingDataGroup), 0,
                             sizeof(SyncBatchNormGatherStatsWithCountsTilingDataGroup)) != EOK,
                    OP_LOGE(context, "memset_s tiling data error"), return ge::GRAPH_FAILED);

        tiling->r = params.r;
        tiling->a = params.a;
        tiling->rUbFactor = params.rUbFactor;
        tiling->aUbFactor = params.aUbFactor;
        tiling->aUbFactorAlign = aUbFactorAlign;
        tiling->rBlkCnt = params.rBlkCnt;
        tiling->rBlkFactor = params.rBlkFactor;
        tiling->preReduceUbSize = params.preReduceUbSize;
        tiling->posReduceUbSize = params.posReduceUbSize;
        tiling->cacheReduceUbSize = params.cacheReduceUbSize;
        tiling->momentum = momentum;
        tiling->epsilon = epsilon;

        OP_LOGI(context,
                "TilingData[Group]: r=%ld a=%ld rUbFactor=%ld aUbFactor=%ld "
                "aUbFactorAlign=%ld rBlkCnt=%ld rBlkFactor=%ld "
                "preReduceUbSize=%ld posReduceUbSize=%ld cacheReduceUbSize=%ld "
                "momentum=%f epsilon=%f usedCoreNum=%ld",
                tiling->r, tiling->a, tiling->rUbFactor, tiling->aUbFactor,
                tiling->aUbFactorAlign, tiling->rBlkCnt, tiling->rBlkFactor,
                tiling->preReduceUbSize, tiling->posReduceUbSize, tiling->cacheReduceUbSize,
                tiling->momentum, tiling->epsilon, params.usedCoreNum);
    } else {
        auto* tiling = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingDataNormal>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(memset_s(tiling, sizeof(SyncBatchNormGatherStatsWithCountsTilingDataNormal), 0,
                             sizeof(SyncBatchNormGatherStatsWithCountsTilingDataNormal)) != EOK,
                    OP_LOGE(context, "memset_s tiling data error"), return ge::GRAPH_FAILED);

        tiling->r = params.r;
        tiling->a = params.a;
        tiling->rUbFactor = params.rUbFactor;
        tiling->aUbFactor = params.aUbFactor;
        tiling->aUbFactorAlign = aUbFactorAlign;
        tiling->aBlkFactor = params.aBlkFactor;
        tiling->preReduceUbSize = params.preReduceUbSize;
        tiling->posReduceUbSize = params.posReduceUbSize;
        tiling->cacheReduceUbSize = params.cacheReduceUbSize;
        tiling->momentum = momentum;
        tiling->epsilon = epsilon;

        OP_LOGI(context,
                "TilingData[Normal]: r=%ld a=%ld rUbFactor=%ld aUbFactor=%ld "
                "aUbFactorAlign=%ld aBlkFactor=%ld "
                "preReduceUbSize=%ld posReduceUbSize=%ld cacheReduceUbSize=%ld "
                "momentum=%f epsilon=%f usedCoreNum=%ld",
                tiling->r, tiling->a, tiling->rUbFactor, tiling->aUbFactor,
                tiling->aUbFactorAlign, tiling->aBlkFactor,
                tiling->preReduceUbSize, tiling->posReduceUbSize, tiling->cacheReduceUbSize,
                tiling->momentum, tiling->epsilon, params.usedCoreNum);
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CalcTilingInfo: 计算tiling切分策略
// ============================================================================
static ge::graphStatus CalcTilingInfo(gert::TilingContext* context,
                                      int64_t r,
                                      int64_t a,
                                      int64_t dtypeSize,
                                      int64_t coreNum,
                                      int64_t ubAvailable,
                                      int64_t cacheLineElems,
                                      int64_t blockSizeElems,
                                      uint64_t blockSize,
                                      TilingParams& params)
{
    params.r = r;
    params.a = a;

    if (a != 1) {
        OP_CHECK_IF(CalcSceneOne(r, a, coreNum, ubAvailable, dtypeSize,
                                  blockSizeElems, cacheLineElems, params) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "CalcSceneOne error"), return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(CalcSceneTwo(r, a, coreNum, ubAvailable, dtypeSize,
                                  cacheLineElems, blockSize, params) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "CalcSceneTwo error"), return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// SyncBatchNormGatherStatsWithCountsTilingFunc: tiling主入口
// ============================================================================
static ge::graphStatus SyncBatchNormGatherStatsWithCountsTilingFunc(gert::TilingContext* context)
{
    // ========== 1. 获取平台运行时信息 ==========
    uint64_t ubSize;
    int64_t coreNum;
    uint64_t cacheLineSize;
    uint64_t blockSize;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum, cacheLineSize, blockSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // ========== 2. 获取shape、属性和dtype信息 (含合轴) ==========
    int64_t r;
    int64_t a;
    ge::DataType dataType;
    float momentum;
    float epsilon;
    OP_CHECK_IF(GetShapeAttrsInfo(context, r, a, dataType, momentum, epsilon) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
    int64_t cacheLineElems = static_cast<int64_t>(cacheLineSize) / dtypeSize;
    int64_t blockSizeElems = static_cast<int64_t>(blockSize) / dtypeSize;
    int64_t ubAvailable = static_cast<int64_t>(ubSize) - static_cast<int64_t>(CACHE_BUF_SIZE);

    // ========== 3. 计算tiling切分策略 ==========
    TilingParams params;
    OP_CHECK_IF(CalcTilingInfo(context, r, a, dtypeSize, coreNum, ubAvailable,
                                cacheLineElems, blockSizeElems, blockSize, params) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CalcTilingInfo error"), return ge::GRAPH_FAILED);

    // ========== 4. 计算aUbFactorAlign (对齐到blockSize，以float个数计) ==========
    int64_t aUbFactorAlign = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.aUbFactor),
        blockSize / static_cast<uint64_t>(sizeof(float))));

    // ========== 5. 计算workspace大小 (基于A总大小对齐cacheline) ==========
    OP_CHECK_IF(SetWorkspaceSize(context, params, cacheLineSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // ========== 6. 填充tiling data并打印 ==========
    OP_CHECK_IF(SetAndPrintTilingData(context, params, momentum, epsilon, aUbFactorAlign) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetAndPrintTilingData error"), return ge::GRAPH_FAILED);

    // ========== 7. 设置BlockDim和TilingKey ==========
    context->SetBlockDim(static_cast<uint32_t>(params.usedCoreNum));

    uint64_t tilingKey = GET_TPL_TILING_KEY(
        static_cast<uint32_t>(params.isGroup ? 1 : 0),
        static_cast<uint32_t>(params.isRA ? 1 : 0));
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// TilingParseForSyncBatchNormGatherStatsWithCounts
// ============================================================================
static ge::graphStatus TilingParseForSyncBatchNormGatherStatsWithCounts(
    gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// tiling注册入口
// ============================================================================
IMPL_OP_OPTILING(SyncBatchNormGatherStatsWithCounts)
    .Tiling(SyncBatchNormGatherStatsWithCountsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsWithCountsCompileInfo>(TilingParseForSyncBatchNormGatherStatsWithCounts);

}  // namespace optiling

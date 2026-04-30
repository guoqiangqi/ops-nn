/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_arch35.cpp
 * \brief SyncBatchNormGatherStatsWithCounts算子的tiling(分块)策略实现
 *
 * 本文件提供了tiling逻辑，将大型计算任务划分为较小的块，以便在AI Core上高效并行执行。
 * 支持两类模板：
 *   - normal模板: 仅A轴做多核切分
 *   - group模板:  A轴和R轴共同做多核切分，核间通过workspace做二次reduce
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_data.h"
#include "op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_key.h"

namespace optiling {

// CACHE_BUF_SIZE: 固定16KB，用于二分累加缓存
constexpr uint64_t CACHE_BUF_SIZE = 16384;
// UB blocksize (bytes)
constexpr uint64_t UB_BLOCK_SIZE = 32;
// 每个核最少处理的数据量 (2KB)
constexpr int64_t MIN_DATA_PER_CORE = 2048;

/*!
 * \brief 获取平台信息，包括UB大小、AI Core数量和cache line大小
 */
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum,
                                        uint64_t& cacheLineSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    cacheLineSize = Ops::Base::GetCacheLineSize(context);

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 获取shape、属性和dtype信息，同时完成输入校验和合轴
 */
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& r, int64_t& a,
                                          ge::DataType& dataType, float& momentum, float& epsilon)
{
    // 校验所有输入shape非空（6路输入）
    for (int i = 0; i < 6; i++) {
        auto inputShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    }

    auto inputMeanAll = context->GetInputShape(0);
    auto shapeMeanAll = Ops::NN::OpTiling::EnsureNotScalar(inputMeanAll->GetStorageShape());

    // 校验dtype: 只支持 fp32/fp16/bf16
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(supportedDtype.count(dataType) == 0, OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);

    // 获取momentum和epsilon属性（带默认值）
    momentum = 0.01f;
    epsilon = 0.00001f;
    auto attrs = context->GetAllAttrs();
    if (attrs != nullptr) {
        auto momentumIter = attrs->find("momentum");
        if (momentumIter != attrs->end()) {
            momentum = momentumIter->second.GetValue<float>();
        }
        auto epsilonIter = attrs->find("epsilon");
        if (epsilonIter != attrs->end()) {
            epsilon = epsilonIter->second.GetValue<float>();
        }
    }

    // 合轴: [0]轴为R轴(reduce轴)，其他轴合并为A轴
    // mean_all/inv_std_all/count_all/mean_broadcast shape为 (N, C, ...)
    // count_sum/running_var shape为 (1, C) or (C,)
    r = shapeMeanAll.GetDim(0);
    a = static_cast<int64_t>(shapeMeanAll.GetShapeSize()) / r;

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 获取算子执行所需的工作空间大小
 *
 * group模板需要workspace: 每个R-block的reduce结果暂存于GM workspace中，
 * 供0号核做二次reduce。workspace大小 = rBlkCnt * aUbFactorAlign * sizeof(float)
 */
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, int64_t aUbFactor,
                                         int64_t rBlkCnt, bool isGroup)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    if (isGroup) {
        int64_t aUbFactorAlign = Ops::Base::CeilAlign(
            aUbFactor, static_cast<int64_t>(UB_BLOCK_SIZE / sizeof(float)));
        currentWorkspace[0] = static_cast<size_t>(rBlkCnt * aUbFactorAlign) * sizeof(float);
    } else {
        currentWorkspace[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief SyncBatchNormGatherStatsWithCounts算子的主tiling函数
 *
 * 计算最优的tiling策略:
 * 1. 检索平台信息(UB大小、AI Core数量、cache line大小)
 * 2. 检索shape和属性信息，完成合轴
 * 3. 计算UB切分因子(rUbFactor, aUbFactor)
 * 4. 计算多核切分因子(aBlkFactor 或 rBlkCnt/rBlkFactor)
 * 5. 根据场景设置tiling key (isGroup, isRA) 和 tiling data
 */
static ge::graphStatus SyncBatchNormGatherStatsWithCountsTilingFunc(gert::TilingContext* context)
{
    // ========== 1. 获取平台运行时信息 ==========
    uint64_t ubSize;
    int64_t coreNum;
    uint64_t cacheLineSize;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum, cacheLineSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // ========== 2. 获取shape、属性和dtype信息 ==========
    int64_t r;
    int64_t a;
    ge::DataType dataType;
    float momentum;
    float epsilon;
    OP_CHECK_IF(GetShapeAttrsInfo(context, r, a, dataType, momentum, epsilon) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    int64_t dtypeSize = static_cast<int64_t>(ge::TypeUtils::DataTypeToSize(dataType));
    int64_t blockSizeElems = static_cast<int64_t>(UB_BLOCK_SIZE) / dtypeSize;
    int64_t cacheLineElems = static_cast<int64_t>(cacheLineSize) / dtypeSize;

    // ubAvailable = ubSize - CACHE_BUF_SIZE
    int64_t ubAvailable = static_cast<int64_t>(ubSize) - static_cast<int64_t>(CACHE_BUF_SIZE);

    // ========== 3. 计算tiling切分策略 ==========
    bool isGroup = false;
    bool isRA = true;
    int64_t rUbFactor = 0;
    int64_t aUbFactor = 0;
    int64_t aUbFactorAlign = 0;
    int64_t aBlkFactor = 0;
    int64_t rBlkCnt = 0;
    int64_t rBlkFactor = 0;
    int64_t usedCoreNum = 0;

    if (a != 1) {
        // ========== 场景一: A != 1 (RA场景) ==========
        isRA = true;

        // Step 1: 计算 a.i (A轴最小UB切分因子)
        // a.i = min(A, cacheLineSize / sizeof(D_T))
        // 对齐到blocksize (32B)
        int64_t ai = std::min(a, cacheLineElems);
        ai = Ops::Base::CeilAlign(ai, blockSizeElems);

        // Step 2: 计算 r.i_orig (R轴UB切分因子原始值)，满足UB空间约束:
        //   ai * 2 * sizeof(D_T)       -- after-reduce 2路输入 (count_sum, running_var)
        // + ai * ri * 4 * sizeof(D_T)  -- before-reduce 4路输入 (mean_all, inv_std_all, count_all, mean_broadcast)
        // + ai * ri * sizeof(float)    -- 中间计算buffer (float32)
        // + ai * 2 * sizeof(D_T)       -- 2路输出 (invert_std, running_var_update)
        // <= ubAvailable
        int64_t fixedCost = ai * 4 * dtypeSize;   // after-reduce inputs + outputs
        int64_t varCostPerRi = ai * (4 * dtypeSize + static_cast<int64_t>(sizeof(float)));
        int64_t riOrig = std::max(static_cast<int64_t>(1),
                                  (ubAvailable - fixedCost) / varCostPerRi);

        if (riOrig > r) {
            // r.i_orig > R: R轴可一次UB全载，走normal模板
            isGroup = false;
            rUbFactor = r;

            // 用 r.i = R 代入约束公式，重新计算 a.i.new (UB内A轴最大的切分因子)
            // aiNew * (4 * dtypeSize + R * (4 * dtypeSize + sizeof(float))) <= ubAvailable
            int64_t fixedCostNew = 4 * dtypeSize;                         // after-reduce 2in + 2out
            int64_t varCostPerRiNew = r * (4 * dtypeSize + static_cast<int64_t>(sizeof(float)));  // before-reduce + buffer
            int64_t aiNew = (ubAvailable) / (fixedCostNew + varCostPerRiNew);
            aiNew = std::max(ai, aiNew);  // aiNew >= ai

            // A轴开多核
            aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
            aBlkFactor = Ops::Base::CeilAlign(aBlkFactor, blockSizeElems);
            aBlkFactor = std::max(aBlkFactor, ai);   // 使用原始 ai, 不是 aiNew
            usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);

            // A轴UB切分
            aUbFactor = std::min(aBlkFactor, aiNew);  // 使用 aiNew
        } else {
            // r.i_orig <= R: R轴较大，不能一次UB全载
            int64_t ri = riOrig;
            rUbFactor = ri;
            aUbFactor = ai;

            int64_t ro = Ops::Base::CeilDiv(r, ri);   // R轴外层循环次数
            int64_t ao = Ops::Base::CeilDiv(a, ai);   // A轴外层循环次数

            if (ao <= coreNum / 2) {
                // a.o <= coreNum/2: A轴核数不够，和R轴一起开多核 → group模板
                isGroup = true;
                rBlkCnt = coreNum / ao;
                rBlkCnt = std::min(ro, rBlkCnt);
                rBlkFactor = Ops::Base::CeilDiv(r, rBlkCnt);
                usedCoreNum = ao * rBlkCnt;
            } else {
                // a.o > coreNum/2: A轴足够开多核 → normal模板
                isGroup = false;
                aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
                aBlkFactor = Ops::Base::CeilAlign(aBlkFactor, blockSizeElems);
                aBlkFactor = std::max(aBlkFactor, ai);
                usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);
            }
        }
    } else {
        // ========== 场景二: A == 1 (纯R场景) ==========
        isRA = false;

        // UB约束:
        //   CeilAlign(2*sizeof(D_T), blockSize)  -- after-reduce 2路输入
        // + ri * 4 * sizeof(D_T)                  -- before-reduce 4路输入
        // + ri * sizeof(float)                    -- 中间计算buffer
        // + CeilAlign(2*sizeof(D_T), blockSize)   -- 2路输出
        // <= ubAvailable
        int64_t alignedChunk = static_cast<int64_t>(Ops::Base::CeilAlign(
            static_cast<uint64_t>(2 * dtypeSize), static_cast<uint64_t>(UB_BLOCK_SIZE)));
        int64_t riVarCost = 4 * dtypeSize + static_cast<int64_t>(sizeof(float));
        int64_t riMaxA1 = (ubAvailable - 2 * alignedChunk) / riVarCost;
        int64_t riA1 = std::max(static_cast<int64_t>(1), riMaxA1);
        riA1 = Ops::Base::FloorAlign(riA1, cacheLineElems);  // 对齐到cacheLine减少拆包
        riA1 = std::max(riA1, static_cast<int64_t>(1));

        // R轴多核切分
        rBlkFactor = Ops::Base::CeilDiv(r, coreNum);
        rBlkFactor = Ops::Base::CeilAlign(rBlkFactor, cacheLineElems);
        rBlkFactor = std::max(rBlkFactor, static_cast<int64_t>(MIN_DATA_PER_CORE / dtypeSize));
        rBlkFactor = std::min(rBlkFactor, r);

        rUbFactor = std::min(rBlkFactor, riA1);
        usedCoreNum = Ops::Base::CeilDiv(r, rBlkFactor);

        isGroup = (usedCoreNum > 1);
        if (isGroup) {
            rBlkCnt = usedCoreNum;
        }

        aUbFactor = 1;
    }

    // 计算aUbFactorAlign: aUbFactor 对齐到 32B (以float为单位即8个float)
    aUbFactorAlign = Ops::Base::CeilAlign(
        aUbFactor, static_cast<int64_t>(UB_BLOCK_SIZE) / static_cast<int64_t>(sizeof(float)));

    // ========== 4. 计算WorkspaceSize ==========
    OP_CHECK_IF(GetWorkspaceSize(context, aUbFactor, rBlkCnt, isGroup) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // ========== 5. 设置tiling数据 ==========
    if (isGroup) {
        auto* tiling = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingDataGroup>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(memset_s(tiling, sizeof(SyncBatchNormGatherStatsWithCountsTilingDataGroup), 0,
                             sizeof(SyncBatchNormGatherStatsWithCountsTilingDataGroup)) != EOK,
                    OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

        tiling->r = r;
        tiling->a = a;
        tiling->rUbFactor = rUbFactor;
        tiling->aUbFactor = aUbFactor;
        tiling->aUbFactorAlign = aUbFactorAlign;
        tiling->rBlkCnt = rBlkCnt;
        tiling->rBlkFactor = rBlkFactor;
        tiling->momentum = momentum;
        tiling->epsilon = epsilon;
    } else {
        auto* tiling = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingDataNormal>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(memset_s(tiling, sizeof(SyncBatchNormGatherStatsWithCountsTilingDataNormal), 0,
                             sizeof(SyncBatchNormGatherStatsWithCountsTilingDataNormal)) != EOK,
                    OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

        tiling->r = r;
        tiling->a = a;
        tiling->rUbFactor = rUbFactor;
        tiling->aUbFactor = aUbFactor;
        tiling->aUbFactorAlign = aUbFactorAlign;
        tiling->aBlkFactor = aBlkFactor;
        tiling->momentum = momentum;
        tiling->epsilon = epsilon;
    }

    // 设置使用的AI Core数量
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // ========== 6. 设置tiling key ==========
    // GET_TPL_TILING_KEY参数顺序: (isGroup, isRA)
    uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint32_t>(isGroup ? 1 : 0),
                                             static_cast<uint32_t>(isRA ? 1 : 0));
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析SyncBatchNormGatherStatsWithCounts的tiling信息
 */
static ge::graphStatus TilingParseForSyncBatchNormGatherStatsWithCounts(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(SyncBatchNormGatherStatsWithCounts)
    .Tiling(SyncBatchNormGatherStatsWithCountsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsWithCountsCompileInfo>(TilingParseForSyncBatchNormGatherStatsWithCounts);

}  // namespace optiling

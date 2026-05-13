/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_fill_tiling_simt.cpp
 * \brief SIMT tiling strategy with dual-path optimization:
 *        - SIMD 搬运 x→y（UB 切分 + 双缓冲）
 *        - SIMT 计算（路径A 稀疏 / 路径B 稠密 mask+顺序写）
 */

#include "inplace_index_fill_tiling_simt.h"
#include "log/log.h"
#include "../../op_kernel/arch35/inplace_index_fill_tiling_key.h"
#include "op_host/tiling_templates_registry.h"

using namespace InplaceIndexFill;

namespace optiling {

// DCache 预留大小：128KB，SIMT 模式下 UB 需要预留给 DCache 使用
constexpr uint64_t DCACHE_SIZE_SIMT = 128 * 1024;
// 最小 block 大小阈值：1KB，如果每核数据量小于此值则以此为准
constexpr uint64_t BLOCK_SPLIT_THRESHOLD = 1024;

// ============================================================================
// IsCapable：SIMT 模板是兜底模板，无条件接受
// ============================================================================
bool InplaceIndexFillTilingSimt::IsCapable()
{
    return true;
}

// ============================================================================
// CalcSimtUsedCoreNum：计算 SIMT 计算侧需要的核数
// 策略：从 MAX_THREAD_NUM 开始，如果核利用率不足 50%，则减半线程数重新计算
// 目的：确保至少使用一半的核，避免核闲置
// ============================================================================
int64_t InplaceIndexFillTilingSimt::CalcSimtUsedCoreNum()
{
    int64_t threadNum = MAX_THREAD_NUM;
    // numel = P * N * Q（x 的总元素数），是路径B的遍历量上界
    int64_t numel = inputData.numel;
    // 每核至少需要 threadNum 个元素才能充分利用线程
    int64_t simtUsedCoreNum = std::min(coreNum_, numel / threadNum);

    // 如果核利用率不足 50%，减半线程数重新计算
    while ((simtUsedCoreNum < (coreNum_ / 2)) && (threadNum > static_cast<int64_t>(MIN_THREAD_NUM))) {
        threadNum = threadNum / 2;
        simtUsedCoreNum = std::min(coreNum_, numel / threadNum);
    }

    return simtUsedCoreNum;
}

// ============================================================================
// DoUBTiling：UB 切分策略
// 将 x 的 numel 个元素切分为多个 block，分配给各核搬运
// 考虑 UB 容量限制和双缓冲
// ============================================================================
void InplaceIndexFillTilingSimt::DoUBTiling()
{
    int64_t simdUsedCoreNum = coreNum_;
    int64_t numel = inputData.numel;
    // 平均每核要处理的元素数
    int64_t numelPerCore = (numel + simdUsedCoreNum - 1) / simdUsedCoreNum;
    int64_t blockSize = 0;
    int64_t tailBlockSize = 0;

    // 如果每核数据量小于阈值（1KB），以阈值大小为 block，重新计算核数
    if (numelPerCore * inputData.xDtypeSize <= static_cast<int64_t>(BLOCK_SPLIT_THRESHOLD)) {
        int64_t numelMinThreshold = BLOCK_SPLIT_THRESHOLD / inputData.xDtypeSize;
        numelPerCore = numelMinThreshold;
        blockSize = numelPerCore;

        int64_t totalSliceNum = (numel + blockSize - 1) / blockSize;
        simdUsedCoreNum = totalSliceNum;
        tailBlockSize = numel - numelPerCore * (simdUsedCoreNum - 1);

        inputData.frontCoreNum = 0;
        inputData.blockSize = blockSize;
        inputData.tailBlockSize = tailBlockSize;
        inputData.loopsPerFrontCore = 1;
        inputData.loopsPerTailCore = 1;
    } else {
        // UB 容量计算：(ubSize - DCache预留) / 双缓冲数 / 元素字节数
        int64_t maxUbAvailable = static_cast<int64_t>((ubSize - DCACHE_SIZE_SIMT) / N_BUFFER / inputData.xDtypeSize);
        // 向下对齐到 32 字节边界（确保 DMA 对齐）
        int64_t oneBlockNum = 32 / inputData.xDtypeSize;
        maxUbAvailable = (maxUbAvailable / oneBlockNum) * oneBlockNum;

        // blockSize = min(每核数据量, UB 最大容量)
        int64_t ubFactor = std::min(numelPerCore, maxUbAvailable);
        blockSize = ubFactor;

        // 根据 blockSize 计算总切片数
        int64_t totalSliceNum = (numel + blockSize - 1) / blockSize;
        tailBlockSize = numel - (totalSliceNum - 1) * blockSize;

        // 将切片分配给各核
        int64_t frontCoreNum = totalSliceNum % simdUsedCoreNum;
        int64_t loopsPerFrontCore = (totalSliceNum + simdUsedCoreNum - 1) / simdUsedCoreNum;
        int64_t loopsPerTailCore = totalSliceNum / simdUsedCoreNum;

        inputData.frontCoreNum = frontCoreNum;
        inputData.blockSize = blockSize;
        inputData.tailBlockSize = tailBlockSize;
        inputData.loopsPerFrontCore = loopsPerFrontCore;
        inputData.loopsPerTailCore = loopsPerTailCore;
    }

    // 使用的核数取 SIMD 搬运核数和 SIMT 计算核数的最大值
    simdUsedCoreNum_ = simdUsedCoreNum;
    simtUsedCoreNum_ = CalcSimtUsedCoreNum();
    usedCoreNum = numel == 0 ? coreNum_ : std::max(simdUsedCoreNum_, simtUsedCoreNum_);
}

// ============================================================================
// DoOpTiling：主 tiling 入口
// ============================================================================
ge::graphStatus InplaceIndexFillTilingSimt::DoOpTiling()
{
    coreNum_ = coreNum;

    // 空 tensor 处理
    if (inputData.preDimProduct == 0 || inputData.dimSize == 0 || inputData.postDimProduct == 0) {
        usedCoreNum = 1;
        simdUsedCoreNum_ = 1;
        simtUsedCoreNum_ = 1;
        SetTilingData();
        return ge::GRAPH_SUCCESS;
    }

    DoUBTiling();
    SetTilingData();

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// GetWorkspaceSize：申请 workspace 内存
// 路径B 需要 N 字节的 mask 位图存放在 workspace 上
// ============================================================================
ge::graphStatus InplaceIndexFillTilingSimt::GetWorkspaceSize()
{
    size_t sysWorkspaceSize = SYS_WORKSPACE_SIZE;
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    }

    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    // workspace = N 字节（mask 位图）+ 系统 workspace
    currentWorkspace[0] = (inputData.dimSize * sizeof(int8_t)) + sysWorkspaceSize;

    // 设置核间同步模式（BuildIndicesMask 需要 SyncAll）
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// GetTilingKey：生成 tiling key
// ============================================================================
uint64_t InplaceIndexFillTilingSimt::GetTilingKey() const
{
    uint64_t templateMode = static_cast<uint64_t>(TPL_MODE_SIMT);
    uint64_t addrMode = static_cast<uint64_t>(TPL_MODE_ADDR_INT32);

    // 如果总数据量超过 INT32_MAX，使用 64 位地址模式
    uint64_t processNum = static_cast<uint64_t>(inputData.indicesNum) *
                          static_cast<uint64_t>(inputData.preDimProduct) *
                          static_cast<uint64_t>(inputData.postDimProduct);
    if (static_cast<uint64_t>(inputData.numel) > static_cast<uint64_t>(INT32_MAX) ||
        processNum > static_cast<uint64_t>(INT32_MAX)) {
        addrMode = static_cast<uint64_t>(TPL_MODE_ADDR_INT64);
    }

    return GET_TPL_TILING_KEY(templateMode, addrMode);
}

// ============================================================================
// SetTilingData：将计算结果写入 tiling 数据结构
// ============================================================================
void InplaceIndexFillTilingSimt::SetTilingData()
{
    auto* tilingData = context_->GetTilingData<InplaceIndexFillSimtTilingData>();
    tilingData->tilingKeySimt = GetTilingKey();
    tilingData->p = inputData.preDimProduct;
    tilingData->n = inputData.dimSize;
    tilingData->q = inputData.postDimProduct;
    tilingData->indicesNum = inputData.indicesNum;
    tilingData->coreNum = coreNum_;
    tilingData->usedCoreNum = usedCoreNum;
    tilingData->simdUsedCoreNum = simdUsedCoreNum_;
    tilingData->simtUsedCoreNum = simtUsedCoreNum_;
    tilingData->frontCoreNum = inputData.frontCoreNum;
    tilingData->blockSize = inputData.blockSize;
    tilingData->tailBlockSize = inputData.tailBlockSize;
    tilingData->loopsPerFrontCore = inputData.loopsPerFrontCore;
    tilingData->loopsPerTailCore = inputData.loopsPerTailCore;
}

// ============================================================================
// DumpTilingInfo：打印 tiling 信息用于调试
// ============================================================================
void InplaceIndexFillTilingSimt::DumpTilingInfo()
{
    auto* tilingData = context_->GetTilingData<InplaceIndexFillSimtTilingData>();
    std::ostringstream info;
    info << "tilingKeySimt: " << tilingData->tilingKeySimt
         << ", p: " << tilingData->p
         << ", n: " << tilingData->n
         << ", q: " << tilingData->q
         << ", indicesNum: " << tilingData->indicesNum
         << ", usedCoreNum: " << tilingData->usedCoreNum
         << ", simdUsedCoreNum: " << tilingData->simdUsedCoreNum
         << ", simtUsedCoreNum: " << tilingData->simtUsedCoreNum
         << ", frontCoreNum: " << tilingData->frontCoreNum
         << ", blockSize: " << tilingData->blockSize
         << ", tailBlockSize: " << tilingData->tailBlockSize
         << ", loopsPerFrontCore: " << tilingData->loopsPerFrontCore
         << ", loopsPerTailCore: " << tilingData->loopsPerTailCore;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

// ============================================================================
// PostTiling：设置 blockDim
// ============================================================================
ge::graphStatus InplaceIndexFillTilingSimt::PostTiling()
{
    context_->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(InplaceIndexFill, InplaceIndexFillTilingSimt, 10);
} // namespace optiling

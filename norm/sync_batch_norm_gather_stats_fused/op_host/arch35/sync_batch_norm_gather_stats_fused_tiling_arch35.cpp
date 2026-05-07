/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sync_batch_norm_gather_stats_fused_tiling_arch35.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include <cstring>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

int64_t SyncBatchNormGatherStatsFusedTiling::FindNearestPower2(int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_THREE) {
        return CONST_TWO;
    } else {
        int64_t num = value - CONST_ONE;
        int64_t pow = ULONG_BIT_LEN - __builtin_clzl(num);
        return (CONST_ONE << pow);
    }
}

int64_t SyncBatchNormGatherStatsFusedTiling::ComputeTileC(
    int64_t ubSize, int64_t nLength, int64_t dtypeSize)
{
    int64_t nAlign = CeilAlign(nLength, vlFp32_);
    
    int64_t countBufSize = nAlign * FP32_SIZE;
    
    int64_t perTileCVar = nAlign * (CONST_TWO * dtypeSize + CONST_TWO * FP32_SIZE);
    int64_t perTileCFixed = dtypeSize + FP32_SIZE + FP32_SIZE + dtypeSize + FP32_SIZE * CONST_THREE;
    
    int64_t availUB = ubSize - countBufSize;
    int64_t tileCMax = availUB / (perTileCVar + perTileCFixed);
    tileCMax = FloorAlign(tileCMax, vlFp32_);
    
    if (tileCMax < vlFp32_) {
        tileCMax = vlFp32_;
    }
    
    int64_t tmpBufActual = CeilAlign(tileCMax * CONST_THREE, vlFp32_) * FP32_SIZE;
    td_.set_tmpBufSize(tmpBufActual);
    
    return tileCMax;
}

ge::graphStatus SyncBatchNormGatherStatsFusedTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfo = context_->GetCompileInfo<SyncBatchNormGatherStatsFusedCompileInfo>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
        coreNum_ = compileInfo->coreNum;
        ubSize_ = compileInfo->ubSize;
        ubBlockSize_ = compileInfo->ubBlockSize;
        vlFp32_ = compileInfo->vlFp32;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSize = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        ubSize_ = static_cast<int64_t>(ubSize);
        ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
        vlFp32_ = Ops::Base::GetVRegSize(context_) / FP32_SIZE;
    }
    
    OP_CHECK_IF(coreNum_ <= 0,
                OP_LOGE(context_->GetNodeName(), "Failed to get core num."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize_ <= 0,
                OP_LOGE(context_->GetNodeName(), "Failed to get ub size."),
                return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsFusedTiling::GetShapeAttrsInfo()
{
    auto meanShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanShapePtr);
    auto meanShape = meanShapePtr->GetStorageShape();
    
    nLength_ = meanShape.GetDim(0);
    cLength_ = meanShape.GetDim(1);
    
    auto meanDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanDesc);
    dtype_ = meanDesc->GetDataType();
    
    isFP16_ = (dtype_ == ge::DT_FLOAT16);
    isBF16_ = (dtype_ == ge::DT_BF16);
    dtypeSize_ = isFP16_ ? FP16_SIZE : (isBF16_ ? BF16_SIZE : FP32_SIZE);
    
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const float* momentumPtr = attrs->GetAttrPointer<float>(0);
    momentum_ = (momentumPtr != nullptr) ? *momentumPtr : 0.1f;
    const float* epsPtr = attrs->GetAttrPointer<float>(1);
    eps_ = (epsPtr != nullptr) ? *epsPtr : 1e-5f;
    
    auto runningMeanDesc = context_->GetOptionalInputDesc(3);
    hasRunningMean_ = (runningMeanDesc != nullptr);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsFusedTiling::DoOpTiling()
{
    int64_t tileC = ComputeTileC(ubSize_, nLength_, dtypeSize_);
    if (tileC > cLength_) {
        tileC = CeilAlign(cLength_, vlFp32_);
    }
    
    int64_t cTiles = CeilDiv(cLength_, tileC);
    int64_t cTail = cLength_ - (cTiles - CONST_ONE) * tileC;
    cTail = CeilAlign(cTail, vlFp32_);
    
    int64_t cPerCore = CeilDiv(cTiles, coreNum_);
    usedCoreNum_ = CeilDiv(cTiles, cPerCore);
    int64_t cTailCoreTiles = cTiles - cPerCore * (usedCoreNum_ - CONST_ONE);
    
    td_.set_nLength(nLength_);
    td_.set_cLength(cLength_);
    td_.set_tileC(tileC);
    td_.set_cTiles(cTiles);
    td_.set_cTail(cTail);
    td_.set_cPerCore(cPerCore);
    td_.set_cTilesPerCore(cPerCore);
    td_.set_cTailCoreTiles(cTailCoreTiles);
    td_.set_usedCoreNum(usedCoreNum_);
    td_.set_momentum(momentum_);
    td_.set_eps(eps_);
    td_.set_isFP16(static_cast<int64_t>(isFP16_));
    td_.set_isBF16(static_cast<int64_t>(isBF16_));
    td_.set_hasRunningMean(static_cast<int64_t>(hasRunningMean_));
    
    return ge::GRAPH_SUCCESS;
}

uint64_t SyncBatchNormGatherStatsFusedTiling::GetTilingKey() const
{
    int64_t key = CONST_ONE;
    if (isFP16_) {
        key = CONST_TWO;
    } else if (isBF16_) {
        key = CONST_THREE;
    }
    return static_cast<uint64_t>(key);
}

ge::graphStatus SyncBatchNormGatherStatsFusedTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(CONST_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    
    int64_t wsSize = usedCoreNum_ * td_.get_tileC() * FP32_SIZE * CONST_THREE;
    wsSize += 16 * 1024 * 1024;
    
    workspaces[0] = static_cast<size_t>(wsSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsFusedTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint16_t>(usedCoreNum_));
    
    size_t tilingDataSize = sizeof(td_);
    errno_t ret = memcpy_s(
        context_->GetRawTilingData()->GetData(),
        context_->GetRawTilingData()->GetCapacity(),
        reinterpret_cast<void*>(&td_),
        tilingDataSize);
    OP_CHECK_IF(ret != EOK,
                OP_LOGE(context_->GetNodeName(), "memcpy_s failed."),
                return ge::GRAPH_FAILED);
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForSyncBatchNormGatherStatsFused(gert::TilingContext* context)
{
    SyncBatchNormGatherStatsFusedTiling op(context);
    return op.DoTiling();
}

ge::graphStatus TilingPrepareForSyncBatchNormGatherStatsFused(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<SyncBatchNormGatherStatsFusedCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(compileInfo->coreNum <= 0,
                OP_LOGE(context->GetNodeName(), "Failed to get core num."),
                return ge::GRAPH_FAILED);
    
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF(compileInfo->ubSize <= 0,
                OP_LOGE(context->GetNodeName(), "Failed to get ub size."),
                return ge::GRAPH_FAILED);
    
    compileInfo->ubBlockSize = Ops::Base::GetUbBlockSize(context);
    compileInfo->vlFp32 = Ops::Base::GetVRegSize(context) / FP32_SIZE;
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SyncBatchNormGatherStatsFused)
    .Tiling(TilingForSyncBatchNormGatherStatsFused)
    .TilingParse<SyncBatchNormGatherStatsFusedCompileInfo>(TilingPrepareForSyncBatchNormGatherStatsFused);

}  // namespace optiling
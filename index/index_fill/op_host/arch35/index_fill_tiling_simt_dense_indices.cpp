/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file index_fill_tiling_simt_dense_indices.cpp
 * \brief
 */

#include "op_api/runtime2_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/util/math_util.h"
#include "tiling/tiling_api.h"
#include "op_api/op_util.h"
#include "log/log.h"
#include "op_common/log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "index_fill_tiling_simt_dense_indices.h"

namespace optiling
{
using namespace IndexFill;

constexpr uint64_t DCACHE_SIZE_SIMT = 128 * 1024;
constexpr uint64_t SIMD_THRESHOLD = 128;
constexpr uint64_t INDICES_DENSE_THRESHOLD = 5;
constexpr int64_t UB_AGLIN_VALUE = 32;
constexpr int64_t N_LIMIT = 64;
constexpr int64_t INDICES_UB_LENGTH = 32;
constexpr int64_t DUP_ELEMENTS_MIN_THRESHOLD = 256;
constexpr int64_t INDICES_UB_FACTOR_MIN_THRESHOLD = 512;

bool IndexFillSimtDenseIndicesTiling::IsCapable()
{
    if (inputData.numel == 0) {
        return false;
    }

    if (inputData.Q * inputData.dtypeSize <= SIMD_THRESHOLD && inputData.P * inputData.Q * inputData.indicesNum > 2048 && inputData.indicesNum >= inputData.N * INDICES_DENSE_THRESHOLD) {
        return true;
    }
    return false;
}

int64_t IndexFillSimtDenseIndicesTiling::GetOptimalIndiceUBFactor(int64_t indicesUbFactor, int64_t indicesNum, int64_t n)
{
    // indicesUbFactor进一步细化设置，indicesUbFactor要尽量大，如此才能更有效的达到去重和防同地址写冲突的效果；同时，尽量多的核并行处理。
    int64_t indicesFactor = std::min(indicesUbFactor, indicesNum);
    while (indicesFactor > INDICES_UB_FACTOR_MIN_THRESHOLD && indicesFactor > n + DUP_ELEMENTS_MIN_THRESHOLD) {
        int64_t totalBlocks = Ops::Base::CeilDiv(indicesNum, indicesFactor);
        if (totalBlocks * TWO > coreNum_) {
            break;
        }

        // 说明每次ub处理，最少有256个重复元素.
        indicesFactor = std::max(n + DUP_ELEMENTS_MIN_THRESHOLD, INDICES_UB_FACTOR_MIN_THRESHOLD);
    }
    return indicesFactor;
}

uint32_t IndexFillSimtDenseIndicesTiling::GetSortTmpSize(ge::DataType indicesDtype, uint32_t shapeSize, bool isDescend)
{
    std::vector<int64_t> shapeVec = { shapeSize };
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = isDescend;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;

    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, indicesDtype, ge::DT_UINT32, false, config, maxValue, minValue);
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling Need tmp buffer %u byte for ac sort api", maxValue);
    return maxValue;
}

int64_t IndexFillSimtDenseIndicesTiling::CalcUsedBufSize(int64_t indicesUbFactor, ge::DataType indicesDtype)
{
    int64_t indicesDtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(indicesDtype));
    int64_t vfLen = Ops::Base::GetVRegSize(context_) / indicesDtypeSize;
    int64_t indicesBuffSize = Ops::Base::CeilDiv(indicesUbFactor + 1, vfLen) * vfLen * indicesDtypeSize + UB_AGLIN_VALUE;
    int64_t sortNeedTmpSize = static_cast<int64_t>(GetSortTmpSize(indicesDtype, indicesUbFactor, false));
    int64_t calcBufSize = (Ops::Base::CeilAlign(indicesUbFactor * indicesDtypeSize, UB_AGLIN_VALUE) * N_BUFFER)            // indicesQueue占用的大小
        + Ops::Base::CeilAlign(indicesBuffSize, UB_AGLIN_VALUE)                                                            // indicesBuff占用的大小
        + Ops::Base::CeilAlign(static_cast<int64_t>(indicesUbFactor * sizeof(int32_t)), UB_AGLIN_VALUE)                    // uniqueIdBuff占用的大小
        + Ops::Base::CeilAlign(sortNeedTmpSize, UB_AGLIN_VALUE);                                                           // sort排序占用的tmp大小
    return calcBufSize;
}

void IndexFillSimtDenseIndicesTiling::DoIndicesTilingTask()
{
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::DoIndicesTilingTask enter 01");
    uint64_t availableUb = ubSize_ - DCACHE_SIZE_SIMT;
    int64_t indicesDtypeSize = static_cast<int64_t>(inputData.indicesDtypeSize);
    int64_t oneBlockNum = Ops::Base::GetUbBlockSize(context_) / indicesDtypeSize;

    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::DoIndicesTilingTask enter 02, ubSize_:%lu", ubSize_);
    int64_t maxUbAvailable = Ops::Base::FloorAlign(static_cast<int64_t>(availableUb), static_cast<int64_t>(UB_AGLIN_VALUE));
    int64_t nBuffer = static_cast<int64_t>(N_BUFFER + 1);
    int64_t maxUbIndicesNum = Ops::Base::FloorAlign(maxUbAvailable / nBuffer / indicesDtypeSize, oneBlockNum);
    int64_t indicesUbFactor = maxUbIndicesNum;
    int64_t calcBufSize = CalcUsedBufSize(indicesUbFactor, inputData.indicesDtype);
    while (calcBufSize > maxUbAvailable) {
        indicesUbFactor = indicesUbFactor - 1024;
        calcBufSize = CalcUsedBufSize(indicesUbFactor, inputData.indicesDtype);
    }

    indicesUbFactor = GetOptimalIndiceUBFactor(indicesUbFactor, static_cast<int64_t>(inputData.indicesNum), static_cast<int64_t>(inputData.N));

    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::DoIndicesTilingTask enter 06, maxUbAvailable:%ld, indicesUbFactor:%ld", maxUbAvailable, indicesUbFactor);

    inputData.indicesUbFactor = indicesUbFactor;
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::DoIndicesTilingTask enter 07");
}

ge::graphStatus IndexFillSimtDenseIndicesTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::DoOpTiling enter 01");
    DoUBTiling();
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::DoOpTiling enter 02");
    DoIndicesTilingTask();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexFillSimtDenseIndicesTiling::PostTiling()
{
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::PostTiling enter 01");
    context_->SetBlockDim(usedCoreNum_);
    context_->SetLocalMemorySize(ubSize_ - DCACHE_SIZE_SIMT);
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::PostTiling enter 02, localMemorySize:%lu", static_cast<uint64_t>(ubSize_ - DCACHE_SIZE_SIMT));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexFillSimtDenseIndicesTiling::GetWorkspaceSize()
{
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::GetWorkspaceSize enter 01");
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = (inputData.N * sizeof(int8_t)) + sysWorkspaceSize_; // workspace上申请额外申请一片内存，用于存放索引位图

    // 涉及到核间同步，需要设置该模式.
    context_->SetScheduleMode(1);
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::GetWorkspaceSize enter 02, sysWorkspaceSize_:%lu, currentWorkspace:%lu", sysWorkspaceSize_, currentWorkspace[0]);
    return ge::GRAPH_SUCCESS;
}

void IndexFillSimtDenseIndicesTiling::SetTilingData()
{
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::SetTilingData enter 01");
    IndexFill::IndexFillSimtDenseIndicesTilingData* tilingData = context_->GetTilingData<IndexFill::IndexFillSimtDenseIndicesTilingData>();
    tilingData->p = static_cast<int64_t>(inputData.P);
    tilingData->n = static_cast<int64_t>(inputData.N);
    tilingData->q = static_cast<int64_t>(inputData.Q);
    tilingData->indicesNum = static_cast<int64_t>(inputData.indicesNum);
    tilingData->coreNum = coreNum_;
    tilingData->usedCoreNum = usedCoreNum_;
    tilingData->simdUsedCoreNum = simdUsedCoreNum_;
    tilingData->simtUsedCoreNum = simtUsedCoreNum_;
    tilingData->frontCoreNum = inputData.frontCoreNum;
    tilingData->blockSize = inputData.blockSize;
    tilingData->tailBlockSize = inputData.tailBlockSize;
    tilingData->loopsPerFrontCore = inputData.loopsPerFrontCore;
    tilingData->loopsPerTailCore = inputData.loopsPerTailCore;
    tilingData->indicesUbFactor = inputData.indicesUbFactor;
    tilingData->frontN = inputData.frontN;
    tilingData->tailN = inputData.tailN;
    tilingData->frontCoreNumN = inputData.frontCoreNumN;
    tilingData->tailCoreNumN = inputData.tailCoreNumN;
    tilingData->tilingKey = GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::SetTilingData enter 02");
}

uint64_t IndexFillSimtDenseIndicesTiling::GetTilingKey() const
{
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::GetTilingKey enter 01");
    uint64_t templateMode = static_cast<uint64_t>(TPL_MODE_TEMPLATE_SIMT_DENSE_INDICES);
    uint64_t dTypeMode = static_cast<uint64_t>(TPL_MODE_DTYPE_B32);
    uint64_t totalDataSize = inputData.numel;
    if (inputData.numel == 0) {
        templateMode = static_cast<uint64_t>(TPL_MODE_TEMPLATE_EMPTY);
    }

    if (totalDataSize > MAX_INT32) {
        dTypeMode = static_cast<uint64_t>(TPL_MODE_DTYPE_B64);
    }
    const uint64_t tilingKey = GET_TPL_TILING_KEY(templateMode, dTypeMode);
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::GetTilingKey enter 02");
    return tilingKey;
}

void IndexFillSimtDenseIndicesTiling::DumpTilingInfo()
{
    OP_LOGI(context_->GetNodeName(), "IndexFillSimtDenseIndicesTiling::DumpTilingInfo enter 01");
    IndexFill::IndexFillSimtDenseIndicesTilingData* tilingData = context_->GetTilingData<IndexFill::IndexFillSimtDenseIndicesTilingData>();
    OP_LOGI(context_->GetNodeName(), "IndexFill tilingInfo is: %s", tilingData->ToString().c_str());
}

REGISTER_OPS_TILING_TEMPLATE(IndexFill, IndexFillSimtDenseIndicesTiling, 6);
}  // namespace optiling

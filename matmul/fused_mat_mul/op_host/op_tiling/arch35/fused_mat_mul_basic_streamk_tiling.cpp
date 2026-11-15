/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_mat_mul_basic_streamk_tiling.cpp
 * \brief
 */
#include "fused_mat_mul_basic_streamk_tiling.h"
#include "fused_mat_mul_builtin_tiling.h"
#include "fused_mat_mul_builtin_tiling_strategy.h"
#include "fused_mat_mul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_3510, BASIC_STREAM_K_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchStreamKTiling, DAV_3510, BATCH_STREAM_K_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_9201, BASIC_STREAM_K_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_9202, BASIC_STREAM_K_INHERITED_FROM_MMV3);

bool FusedMatMulStreamKTiling::IsCapable()
{
    if (args_.batchInfo->batchC > 1) {
        return false;
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    // Only the op types in FusedOpTypeSupportStreamK support Stream-K.
    if (FusedOpTypeSupportStreamK.find(opType) == FusedOpTypeSupportStreamK.end()) {
        return false;
    }

    // AIV epilogues only support pure SK here (no mixed DP and SK tiles).
    if (opType == "add" || opType == "mul" || IsGeluOpType(opType)) {
        constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
        constexpr uint64_t NUM_TWO = 2UL;
        uint64_t mCnt = (args_.mValue + BASIC_BLOCK_SIZE_256 - 1) / BASIC_BLOCK_SIZE_256;
        uint64_t nCnt = (args_.nValue + BASIC_BLOCK_SIZE_256 - 1) / BASIC_BLOCK_SIZE_256;
        uint64_t totalMNCnt = mCnt * nCnt;
        // Pure SK requires totalMNCnt <= aicNum / 2
        // If totalMNCnt > aicNum / 2, will generate DP tiles that cannot do mul and add fusion
        if (totalMNCnt > compileInfo_.aicNum / NUM_TWO) {
            return false;
        }
    }

    return MatMulV3BasicStreamKTiling::IsCapable();
}

ge::graphStatus FusedMatMulStreamKTiling::DoOpTiling()
{
    // add/mul纯SK切TENSOR_LEVEL; 其余opType及splitK保持BASIC.
    ge::graphStatus status = MatMulV3BasicStreamKTiling::DoOpTiling();
    auto attrs = context_->GetAttrs();
    const char* opTypePtr = attrs != nullptr ? attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX) : nullptr;
    std::string opType = opTypePtr == nullptr ? "" : opTypePtr;
    if (IsAddMulOpType(opType) && !isSplitK_) {
        basicApi_ = false;
    }
    return status;
}

bool FusedMatMulBatchStreamKTiling::IsCapable()
{
    if (!IsFusedMatMulBmmShape(context_)) {
        return false;
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType != "relu" && opType != "add" && opType != "mul") {
        return false;
    }

    return BatchMatMulV3BasicStreamKTiling::IsCapable();
}

ge::graphStatus FusedMatMulBatchStreamKTiling::DoOpTiling()
{
    ge::graphStatus status = BatchMatMulV3BasicStreamKTiling::DoOpTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    auto attrs = context_->GetAttrs();
    const char* opTypePtr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    std::string opType = opTypePtr == nullptr ? "" : opTypePtr;
    if (!IsAddMulOpType(opType)) {
        // relu keeps the inherited Tensor Stream-K path and its workspace contract.
        return status;
    }
    useMixStreamK_ = CanUseMixStreamK();
    return status;
}

// The kernel runs the shared-UB Mix implementation for every non-FP32 batch Add/Mul, and its
// SK partials live in fixed 256x256 FP32 workspace slots addressed by the reducer, not by the
// parent's tiling tile. Admit only geometry whose layout is accounted for, and let the
// registry try another strategy otherwise:
//  * a tile larger than one slot would overrun the partial slot;
//  * a zero MN remainder leaves no SK task to reduce;
//  * the slot count (tail tiles x K slices x batch) must fit the AIC-sized reservation;
//  * a DP tile's resident MM rows plus one scratch row must fit per-AIV UB;
//  * the reducer's partial plus staging buffers must fit the UB budget of one AIV.
bool FusedMatMulBatchStreamKTiling::CanUseMixStreamK() const
{
    constexpr uint64_t TASK_RATION = 2UL;   // 1 AIC : 2 AIV, already required by the parent
    constexpr uint64_t STAGING_TILES = 2UL; // x3 staging tile plus the fused result tile
    constexpr uint64_t SLOT_TILE = 256UL;   // fixed workspace slot edge, see the Mix kernel
    constexpr uint64_t GAP_UNIT = 32UL;     // UB2GM_SRCGAP_UNIT in the reducer
    if (compileInfo_.npuArch != NpuArch::DAV_3510) {
        return false;
    }
    if (args_.cType != ge::DT_FLOAT16 && args_.cType != ge::DT_BF16) {
        return false;
    }
    if (batchInfo_ == nullptr || batchInfo_->batchC == 0) {
        return false;
    }
    uint64_t baseM = runInfo_.baseM;
    uint64_t baseN = runInfo_.baseN;
    uint64_t kCnt = runInfo_.tailInfo.kCnt;
    uint64_t coreNum = compileInfo_.aicNum;
    if (baseM == 0 || baseN == 0 || kCnt == 0 || coreNum == 0 || runInfo_.singleCoreK == 0) {
        return false;
    }
    if (baseM > SLOT_TILE || baseN > SLOT_TILE) {
        return false;
    }
    uint64_t mTiles = (args_.mValue + baseM - 1) / baseM;
    uint64_t nTiles = (args_.nValue + baseN - 1) / baseN;
    if (mTiles == 0 || nTiles == 0 || mTiles > UINT64_MAX / nTiles) {
        return false;
    }
    uint64_t mnTiles = mTiles * nTiles;
    uint64_t tailTiles = mnTiles % coreNum;
    if (tailTiles == 0) {
        return false;
    }
    if (tailTiles > UINT64_MAX / kCnt || tailTiles * kCnt > UINT64_MAX / batchInfo_->batchC) {
        return false;
    }
    uint64_t skTasks = tailTiles * kCnt * batchInfo_->batchC;
    if (skTasks > coreNum) {
        return false;
    }
    if (mnTiles >= coreNum) {
        auto attrs = context_ == nullptr ? nullptr : context_->GetAttrs();
        const int64_t* innerPrecise = attrs == nullptr ? nullptr :
                                                         attrs->GetAttrPointer<int64_t>(ATTR_INNER_PRECISE_IDX);
        if (innerPrecise == nullptr ||
            (*innerPrecise != INNER_PRECISE_HIGH_PRECISION && *innerPrecise != INNER_PRECISE_HIGH_PERFORMANCE)) {
            return false;
        }
        // Mirror RunTile: Align(N, max(C0(MmOutType), DMA alignment)) elements per
        // row, ceil(M/2) resident rows, and at least one staged scratch row.
        constexpr uint64_t UB_BLOCK_BYTES = 32UL;
        uint64_t outBytes = static_cast<uint64_t>(ge::GetSizeByDataType(args_.cType));
        bool floatMm = *innerPrecise == INNER_PRECISE_HIGH_PRECISION;
        uint64_t mmOutBytes = floatMm ? DATA_SIZE_FP32 : outBytes;
        uint64_t rowAlign = std::max(UB_BLOCK_BYTES / mmOutBytes, UB_BLOCK_BYTES / outBytes);
        uint64_t dpN = std::min(baseN, static_cast<uint64_t>(args_.nValue));
        uint64_t paddedN = (dpN + rowAlign - 1) / rowAlign * rowAlign;
        uint64_t dpM = std::min(baseM, static_cast<uint64_t>(args_.mValue));
        uint64_t localRows = (dpM + TASK_RATION - 1) / TASK_RATION;
        uint64_t mmBytes = localRows * paddedN * mmOutBytes;
        uint64_t scratchRowBytes = paddedN * ((floatMm ? 1UL : 2UL) * DATA_SIZE_FP32 + outBytes);
        if (mmBytes > compileInfo_.ubSize || scratchRowBytes > compileInfo_.ubSize - mmBytes) {
            return false;
        }
    }
    // Reducer rows per AIV and K slice, mirroring BlockEpilogueStreamKFusion::UpdateAivParams.
    uint64_t rowGroups = kCnt * TASK_RATION;
    uint64_t rowsPerGroup = (baseM + rowGroups - 1) / rowGroups;
    if (rowsPerGroup == 0) {
        return false;
    }
    uint64_t srcGapUnit = (GAP_UNIT + baseN - 1) / baseN;
    uint64_t rowsPerBurst = (rowsPerGroup + srcGapUnit - 1) / srcGapUnit * srcGapUnit;
    uint64_t burst = (rowsPerBurst + TASK_RATION - 1) / TASK_RATION;
    if (burst == 0 || baseN > UINT64_MAX / burst) {
        return false;
    }
    uint64_t tileElems = burst * baseN;
    uint64_t buffers = kCnt + STAGING_TILES;
    if (tileElems > UINT64_MAX / (buffers * DATA_SIZE_FP32)) {
        return false;
    }
    return tileElems * buffers * DATA_SIZE_FP32 <= compileInfo_.ubSize;
}

std::vector<size_t> FusedMatMulBatchStreamKTiling::GetWorkspaceSize() const
{
    if (!useMixStreamK_) {
        return BatchMatMulV3BasicStreamKTiling::GetWorkspaceSize();
    }
    // The Basic Mix kernel addresses fixed FP32 slots after the system prefix.
    size_t workspaceSize = compileInfo_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_FP32 +
                           RPC_WORKSIZE * MB_SIZE;
    OP_LOGI(args_.opName, "FusedMatMul batch streamk workspace size is %lu", workspaceSize);
    return {workspaceSize};
}

ge::graphStatus FusedMatMulBatchStreamKTiling::AdjustOpTiling()
{
    ge::graphStatus status = BatchMatMulV3BasicStreamKTiling::AdjustOpTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    // The kernel picks the Mix implementation from the output dtype alone, so a rejected
    // Add/Mul must not publish this strategy: its partials would be written to fixed
    // 256x256 slots while GetWorkspaceSize() had already fallen back to the parent's
    // smaller buffer. Failing here lets the registry try the next strategy instead.
    auto attrs = context_->GetAttrs();
    const char* opTypePtr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    std::string opType = opTypePtr == nullptr ? "" : opTypePtr;
    useMixStreamK_ = IsAddMulOpType(opType) && CanUseMixStreamK();
    if (IsAddMulOpType(opType) && args_.cType != ge::DT_FLOAT && !useMixStreamK_) {
        OP_LOGD(args_.opName, "FusedMatMul batch streamk mixes not admitted, fall back to next strategy");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t FusedMatMulBatchStreamKTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    MatMulV3ApiLevel apiLevel = opType == "relu" ? MatMulV3ApiLevel::TENSOR_LEVEL : MatMulV3ApiLevel::BASIC_LEVEL;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetBatchModel(MatMulV3BatchModel::FUSED_BATCH_MODEL)
        .SetModel(MatMulV3Model::STREAM_K)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(GetL0C2OutFlag())
        .SetApiLevel(apiLevel)
        .GetTilingKey();
}

} // namespace fused_matmul
} // namespace optiling

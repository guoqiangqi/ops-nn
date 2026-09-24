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
 * \file quant_batch_matmul_v4_reg_base_tiling.cpp
 * \brief
 */
#include <numeric>

#include "util/math_util.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "quant_batch_matmul_v4_reg_base_tiling.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "error_util.h"

using AscendC::BLOCK_CUBE;   // uint32_t
using AscendC::ONE_BLK_SIZE; // uint32_t

namespace optiling {
using namespace matmul_v4;

namespace {
// Host mirrors of the device BlockSchedulerMatmulSwatWithTailSplit tail logic (tensor repo,
// blaze/gemm/block/block_scheduler_matmul_swat_with_tail_split.h): the host must reproduce
// the scheduler's tile counting exactly to choose the tail merge/split params and the
// launch core count. SWAT_WINDOW_LEN mirrors blaze WINDOW_LEN (common_utils.h).
constexpr uint64_t SWAT_WINDOW_LEN = 4UL;
constexpr uint64_t SWAT_ALIGN_16 = 16UL;
constexpr uint64_t SWAT_ALIGN_32 = 32UL;
constexpr uint64_t SWAT_CACHE_LINE = 128UL;

struct SwatTailParam {
    uint64_t mSize{0};
    uint64_t nSize{0};
    uint64_t kSize{0};
    uint64_t baseM{0};
    uint64_t baseN{0};
    uint64_t aicNum{0};
    bool weightNz{false};

    uint64_t mCnt{1};
    uint64_t nCnt{1};
    uint64_t totalCnt{1};
    uint64_t tailBlockCnt{0};
    uint64_t mTailSize{0};
    uint64_t nTailSize{0};
    uint64_t mBaseTailSplitCnt{1};
    uint64_t nBaseTailSplitCnt{1};
    uint64_t mTailMain{0};
    uint64_t nTailMain{0};
    uint64_t mTailTile{1};
    uint64_t nTailTile{1};
};

// Mirrors the scheduler GetSingleCoreM: merged tail rows carry mTailMain instead of baseM.
uint64_t GetSwatSingleCoreM(const SwatTailParam& p, uint64_t mTileIdx)
{
    uint64_t mBaseNormCnt = p.mCnt - p.mBaseTailSplitCnt;
    if (mTileIdx >= mBaseNormCnt) {
        uint64_t mMergeSize = p.mSize - mBaseNormCnt * p.baseM;
        uint64_t mBaseTailMain = p.mBaseTailSplitCnt == 1UL ? mMergeSize : p.mTailMain;
        uint64_t mBaseTailLast = mMergeSize - (p.mBaseTailSplitCnt - 1UL) * mBaseTailMain;
        return mTileIdx < p.mCnt - 1UL ? mBaseTailMain : mBaseTailLast;
    }
    return p.baseM;
}

uint64_t GetSwatSingleCoreN(const SwatTailParam& p, uint64_t nTileIdx)
{
    uint64_t nBaseNormCnt = p.nCnt - p.nBaseTailSplitCnt;
    if (nTileIdx >= nBaseNormCnt) {
        uint64_t nMergeSize = p.nSize - nBaseNormCnt * p.baseN;
        uint64_t nBaseTailMain = p.nBaseTailSplitCnt == 1UL ? nMergeSize : p.nTailMain;
        uint64_t nBaseTailLast = nMergeSize - (p.nBaseTailSplitCnt - 1UL) * nBaseTailMain;
        return nTileIdx < p.nCnt - 1UL ? nBaseTailMain : nBaseTailLast;
    }
    return p.baseN;
}

// Mirrors the scheduler GetLogicalTileCoord: windowed M-fast traversal with N reversal on
// odd window rows; identifies which base tiles the global tail-block range covers.
void GetSwatLogicalTileCoord(const SwatTailParam& p, uint64_t tileIdx, uint64_t& mTileIdx, uint64_t& nTileIdx)
{
    uint64_t mCoreNum = std::min(SWAT_WINDOW_LEN, p.mCnt);
    uint64_t mainRow = p.mCnt / mCoreNum - 1UL;
    uint64_t mTailCoreNum = p.mCnt - mCoreNum * mainRow;
    uint64_t rowIdx = tileIdx / (mCoreNum * p.nCnt);
    if (rowIdx < mainRow) {
        uint64_t localTileIdx = tileIdx - rowIdx * mCoreNum * p.nCnt;
        mTileIdx = rowIdx * mCoreNum + localTileIdx % mCoreNum;
        nTileIdx = (localTileIdx / mCoreNum) % p.nCnt;
    } else {
        rowIdx = mainRow;
        uint64_t tailIdx = tileIdx - mainRow * mCoreNum * p.nCnt;
        mTileIdx = mainRow * mCoreNum + tailIdx % mTailCoreNum;
        nTileIdx = (tailIdx / mTailCoreNum) % p.nCnt;
    }
    if ((rowIdx & 1UL) != 0UL) {
        nTileIdx = p.nCnt - 1UL - nTileIdx;
    }
}

// Mirrors the scheduler CalcValidSplit: how many valid sub-tiles one base tile splits into.
uint64_t CalcSwatValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN, uint64_t mTile, uint64_t nTile)
{
    uint64_t singleCoreMSplit = ops::CeilAlign(ops::CeilDiv(singleCoreM, mTile), SWAT_ALIGN_16);
    uint64_t singleCoreNSplit = ops::CeilAlign(ops::CeilDiv(singleCoreN, nTile), SWAT_ALIGN_16);
    uint64_t validM = std::min(mTile, ops::CeilDiv(singleCoreM, singleCoreMSplit));
    uint64_t validN = std::min(nTile, ops::CeilDiv(singleCoreN, singleCoreNSplit));
    return validM * validN;
}

// Mirrors the scheduler tail tile counting: the compact sub-tile count of the global tail
// blocks (equals the device totalTileNum when every base tile is a tail block, i.e. when
// totalCnt < aicNum).
uint64_t CalcSwatTailTileNum(const SwatTailParam& p, uint64_t mTile, uint64_t nTile)
{
    uint64_t tailTileNum = 0UL;
    uint64_t baseRoundTileNum = p.totalCnt - p.tailBlockCnt;
    for (uint64_t tailIdx = 0UL; tailIdx < p.tailBlockCnt; ++tailIdx) {
        uint64_t mTileIdx = 0UL;
        uint64_t nTileIdx = 0UL;
        GetSwatLogicalTileCoord(p, baseRoundTileNum + tailIdx, mTileIdx, nTileIdx);
        tailTileNum += CalcSwatValidSplitCount(GetSwatSingleCoreM(p, mTileIdx), GetSwatSingleCoreN(p, nTileIdx), mTile,
                                               nTile);
    }
    return tailTileNum;
}

// Tail merge (MX WeightQuantMxSwatTilingSolver::OptimizeEdgeBasicBlock pattern): repack the
// trailing window rows at a smaller aligned pitch so near-empty tail rows waste less padded
// compute. The merge moves tail-row origins off the base pitch, so require the inner (K)
// axis to be cache-line aligned (fp8 A rows are k bytes).
void OptimizeSwatEdgeBasicBlock(SwatTailParam& p)
{
    if (p.mCnt == 1UL && p.nCnt == 1UL) {
        return;
    }
    bool isInnerAxisAlign = (p.kSize % SWAT_CACHE_LINE) == 0UL;

    if (p.mCnt > 1UL && p.mTailSize > 0UL && isInnerAxisAlign) {
        uint64_t baseTailCntMax = std::min((p.baseM - p.mTailSize) / SWAT_ALIGN_16, p.mCnt);
        uint64_t windowSize = std::min(SWAT_WINDOW_LEN, p.mCnt);
        uint64_t mainWindowNum = p.mCnt / windowSize - 1UL;
        uint64_t tailWindowSize = p.mCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * p.baseM;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = ops::CeilAlign(ops::CeilDiv(mergeLen * p.baseM + p.mTailSize, mergeLen + 1UL),
                                                  SWAT_ALIGN_16);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * p.baseM + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                p.mTailMain = newTailMain;
                p.mBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }

    // NZ keeps the merged N pitch on the 32-wide fractal boundary (tile nOffset must stay
    // n1-aligned); skip the N merge entirely unless baseN itself is 32-aligned.
    bool nMergeAllowed = isInnerAxisAlign && (!p.weightNz || p.baseN % SWAT_ALIGN_32 == 0UL);
    if (p.nCnt > 1UL && p.nTailSize > 0UL && nMergeAllowed) {
        uint64_t alignSize = p.weightNz ? SWAT_ALIGN_32 : SWAT_ALIGN_16;
        uint64_t baseTailCntMax = std::min((p.baseN - p.nTailSize) / alignSize, p.nCnt);
        uint64_t windowSize = std::min(SWAT_WINDOW_LEN, p.nCnt);
        uint64_t mainWindowNum = p.nCnt / windowSize - 1UL;
        uint64_t tailWindowSize = p.nCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * p.baseN;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = ops::CeilAlign(ops::CeilDiv(mergeLen * p.baseN + p.nTailSize, mergeLen + 1UL),
                                                  alignSize);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * p.baseN + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                p.nTailMain = newTailMain;
                p.nBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }
}

// Tail split (MX WeightQuantMxSwatTilingSolver::CalcTailBasicBlock pattern): split the
// global tail tiles into mTile x nTile sub-tiles to keep idle cores busy, growing the
// split factors while the resulting tail tile count stays within aicNum. The N axis never
// splits under NZ: split sub-tile origins are only 16-aligned, but NZ needs 32.
void CalcSwatTailBasicBlock(SwatTailParam& p)
{
    OP_LOGD("product CalcSwatTailBasicBlock.....");
    if (p.tailBlockCnt == 0UL) {
        return;
    }
    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    uint64_t& preSplitValid = p.mTailSize >= p.nTailSize ? mTile : nTile;
    uint64_t& secSplitValid = p.mTailSize >= p.nTailSize ? nTile : mTile;
    uint64_t mTileMax = ops::CeilDiv(p.baseM, SWAT_ALIGN_16);
    uint64_t nTileMax = p.weightNz ? 1UL : ops::CeilDiv(p.baseN, SWAT_ALIGN_16);
    uint64_t preSplitMax = p.mTailSize >= p.nTailSize ? mTileMax : nTileMax;
    uint64_t secSplitMax = p.mTailSize >= p.nTailSize ? nTileMax : mTileMax;
    bool splitMFirst = p.mTailSize >= p.nTailSize;
    bool updated = true;
    while (updated) {
        updated = false;
        uint64_t currentUsedCoreNum = CalcSwatTailTileNum(p, mTile, nTile);
        uint64_t preCandidateM = splitMFirst ? preSplit + 1UL : secSplit;
        uint64_t preCandidateN = splitMFirst ? secSplit : preSplit + 1UL;
        uint64_t preCandidateUsedCoreNum = CalcSwatTailTileNum(p, preCandidateM, preCandidateN);
        if (preSplit < preSplitMax && preCandidateUsedCoreNum <= p.aicNum &&
            preCandidateUsedCoreNum > currentUsedCoreNum) {
            preSplitValid = ++preSplit;
            updated = true;
            currentUsedCoreNum = preCandidateUsedCoreNum;
        }
        uint64_t secCandidateM = splitMFirst ? preSplit : secSplit + 1UL;
        uint64_t secCandidateN = splitMFirst ? secSplit + 1UL : preSplit;
        uint64_t secCandidateUsedCoreNum = CalcSwatTailTileNum(p, secCandidateM, secCandidateN);
        if (secSplit < secSplitMax && secCandidateUsedCoreNum <= p.aicNum &&
            secCandidateUsedCoreNum > currentUsedCoreNum) {
            secSplitValid = ++secSplit;
            updated = true;
        }
    }
    p.mTailTile = mTile;
    p.nTailTile = nTile;
}

SwatTailParam BuildSwatTailParam(const qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams& tilingData, uint32_t aicNum,
                                 bool weightNz)
{
    SwatTailParam p;
    p.mSize = tilingData.mSize;
    p.nSize = tilingData.nSize;
    p.kSize = tilingData.kSize;
    p.baseM = static_cast<uint64_t>(tilingData.matmulTiling.baseM);
    p.baseN = static_cast<uint64_t>(tilingData.matmulTiling.baseN);
    p.aicNum = aicNum;
    p.weightNz = weightNz;
    // Carry the current tail params so the counting mirrors see the merge state; when the
    // params are still the struct defaults this is the degenerate natural-remainder view.
    p.mBaseTailSplitCnt = tilingData.mBaseTailSplitCnt;
    p.nBaseTailSplitCnt = tilingData.nBaseTailSplitCnt;
    p.mTailMain = tilingData.mTailMain;
    p.nTailMain = tilingData.nTailMain;
    p.mTailTile = tilingData.mTailTile;
    p.nTailTile = tilingData.nTailTile;
    p.mCnt = ops::CeilDiv(p.mSize, p.baseM);
    p.nCnt = ops::CeilDiv(p.nSize, p.baseN);
    p.totalCnt = p.mCnt * p.nCnt;
    p.tailBlockCnt = p.totalCnt % p.aicNum;
    p.mTailSize = p.mSize - (p.mCnt - 1UL) * p.baseM;
    p.nTailSize = p.nSize - (p.nCnt - 1UL) * p.baseN;
    return p;
}
} // namespace

bool QuantBatchMatmulV4RegBase::IsCapable() { return true; }

ge::graphStatus QuantBatchMatmulV4RegBase::DoOpTiling()
{
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(inputParams_.opName, "unable to get pointer of tiling data"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CustomCheck(), OP_LOGE(inputParams_.opName, "Custom check failed."), return ge::GRAPH_FAILED);

    if (!CheckCoreNum()) {
        OP_LOGE(inputParams_.opName, "Check CoreNum failed.");
        return ge::GRAPH_FAILED;
    }

    uint64_t weightBlockAlignSize = GetBlockAlignSizeByDataType(inputParams_.bDtype);
    // transB的场景
    tilingData_.kAlign = ops::CeilAlign(inputParams_.kSize, weightBlockAlignSize);
    tilingData_.nAlign = inputParams_.nSize;
    tilingData_.kSize = inputParams_.kSize;
    tilingData_.nSize = inputParams_.nSize;
    tilingData_.mSize = inputParams_.mSize;

    PlatformParam platformParam = {aicNum_,
                                   aicNum_,
                                   static_cast<int64_t>(aicoreParams_.ubSize),
                                   static_cast<int64_t>(aicoreParams_.l1Size),
                                   L0A_SIZE_V100,
                                   L0B_SIZE_V100,
                                   L0C_SIZE_V100,
                                   CACHE_LINE_V100,
                                   MIN_CACHE_LINE_V100,
                                   FREQUENCY_v100,
                                   HBM_BANDWIDTH_V100,
                                   L2_BANDWIDTH_V100};
    tilingSolver_.SetPlatformParam(platformParam);
    tilingSolver_.SetShape(inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupSize);
    tilingSolver_.SetAttr(inputParams_.opName, inputParams_.transA, inputParams_.transB, inputParams_.hasBias,
                          inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ);
    tilingSolver_.SetQuantType(inputParams_.antiQuantType == QuantType::MX);
    tilingSolver_.SetDtypeBits(GetDtypeBits(inputParams_.aDtype), GetDtypeBits(inputParams_.bDtype),
                               GetDtypeBits(inputParams_.biasDtype), B64_BITS);
    OP_CHECK_IF(!tilingSolver_.GetBasicBlockTiling(),
                OP_LOGE(inputParams_.opName, "Unable to get matmul tiling for mnk[%lu, %lu, %lu]", inputParams_.mSize,
                        inputParams_.nSize, inputParams_.kSize),
                return ge::GRAPH_FAILED);
    SetMatmulTiling();
    SetBubTiling();
    SetSwatTailTiling();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4RegBase::GetWorkspaceSize()
{
    workspaceSize_ = WORKSPACE_SIZE;
    workspaceSize_ += tilingData_.cubeNumBlocksN * tilingData_.cubeNumBlocksM * sizeof(uintptr_t);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4RegBase::PostTiling()
{
    // SWAT launch core count (MX pattern): launch every AIC when the base tiles cover them,
    // otherwise the split-aware tail tile count (the device scheduler's GetTileCount);
    // blocks past tileNum retire before InitSync on both core types.
    auto status = SerializeTilingData(&tilingData_, sizeof(tilingData_), GetSwatLaunchCoreNum());
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    PrintCVTilingData(true);
    return ge::GRAPH_SUCCESS;
}

// Chooses the SWAT tail params: edge merge first (repack near-empty trailing windows at a
// smaller pitch), then tail split (grow sub-tile factors while the tail tile count stays
// within aicNum). Degenerate results (all-ones) keep the natural-remainder tail geometry.
void QuantBatchMatmulV4RegBase::SetSwatTailTiling()
{
    SwatTailParam p = BuildSwatTailParam(tilingData_, aicNum_, inputParams_.weightNz);
    OptimizeSwatEdgeBasicBlock(p);
    CalcSwatTailBasicBlock(p);

    tilingData_.mTailTile = p.mTailTile;
    tilingData_.nTailTile = p.nTailTile;
    tilingData_.mBaseTailSplitCnt = p.mBaseTailSplitCnt;
    tilingData_.nBaseTailSplitCnt = p.nBaseTailSplitCnt;
    tilingData_.mTailMain = p.mTailMain;
    tilingData_.nTailMain = p.nTailMain;
}

// Mirrors the device tile total under the chosen split factors: with enough base tiles
// every core launches; otherwise the compact tail tile count is the tile total (all base
// tiles are tail blocks when totalCnt < aicNum).
uint32_t QuantBatchMatmulV4RegBase::GetSwatLaunchCoreNum() const
{
    SwatTailParam p = BuildSwatTailParam(tilingData_, aicNum_, inputParams_.weightNz);
    if (p.totalCnt >= p.aicNum) {
        return aicNum_;
    }
    return static_cast<uint32_t>(CalcSwatTailTileNum(p, tilingData_.mTailTile, tilingData_.nTailTile));
}

void QuantBatchMatmulV4RegBase::SetBubTiling()
{
    int64_t nBubSize;
    int64_t kBubSize;
    GetBubTilingA8W4(nBubSize, kBubSize);
    tilingData_.nBubSize = nBubSize;
    tilingData_.kBubSize = kBubSize;
}

void QuantBatchMatmulV4RegBase::SetMatmulTiling()
{
    const BasicBlockParam& tilingRes = tilingSolver_.GetTilingResult();
    tilingData_.cubeNumBlocksM = static_cast<uint8_t>(tilingRes.mDim);
    tilingData_.cubeNumBlocksN = static_cast<uint8_t>(tilingRes.nDim);

    tilingData_.matmulTiling.M = tilingRes.mSize;
    tilingData_.matmulTiling.Ka = tilingRes.kSize;
    tilingData_.matmulTiling.N = tilingRes.nSize;
    tilingData_.matmulTiling.Kb = tilingRes.kSize;
    tilingData_.matmulTiling.singleCoreM = tilingRes.l1Param.stepM * tilingRes.basicBlock.baseM;
    tilingData_.matmulTiling.singleCoreK = tilingRes.l1Param.stepKa * tilingRes.basicBlock.baseK;
    tilingData_.matmulTiling.singleCoreN = tilingRes.l1Param.stepN * tilingRes.basicBlock.baseN;

    tilingData_.matmulTiling.baseM = tilingRes.basicBlock.baseM;
    tilingData_.matmulTiling.baseN = tilingRes.basicBlock.baseN;
    tilingData_.matmulTiling.baseK = tilingRes.basicBlock.baseK;
    tilingData_.matmulTiling.dbL0A = DB_BUFFER;
    tilingData_.matmulTiling.dbL0B = DB_BUFFER;
    tilingData_.matmulTiling.dbL0C = 1;

    tilingData_.matmulTiling.stepM = tilingRes.l1Param.stepM;
    tilingData_.matmulTiling.stepN = tilingRes.l1Param.stepN;
    tilingData_.matmulTiling.stepKa = tilingRes.l1Param.stepKa;
    tilingData_.matmulTiling.stepKb = tilingRes.l1Param.stepKb;
    tilingData_.matmulTiling.depthA1 = tilingRes.l1Param.A1BufferNum * tilingRes.l1Param.stepM *
                                       tilingRes.l1Param.stepKa;
    tilingData_.matmulTiling.depthB1 = tilingRes.l1Param.B1BufferNum * tilingRes.l1Param.stepN *
                                       tilingRes.l1Param.stepKb;
    tilingData_.matmulTiling.iterateOrder = tilingRes.l1Param.iterateOrder;

    tilingData_.matmulTiling.isBias = static_cast<int32_t>(inputParams_.hasBias);
    tilingData_.hasX1Scale = static_cast<int32_t>(inputParams_.hasX1Scale);
    tilingData_.hasX2Scale = static_cast<int32_t>(inputParams_.hasX2Scale);
    tilingData_.matmulTiling.shareL1Size = 0;
    tilingData_.matmulTiling.shareL0CSize = 0;

    uint32_t scaleFactorA = static_cast<uint32_t>(tilingRes.l1Param.scaleFactor);
    uint32_t scaleFactorB = static_cast<uint32_t>(tilingRes.l1Param.scaleFactor);
    tilingData_.matmulTiling.mxTypePara = (scaleFactorB << B8_BITS) + scaleFactorA;
    tilingData_.AL1Pingpong = tilingRes.l1Param.A1BufferNum;
    tilingData_.BL1Pingpong = tilingRes.l1Param.B1BufferNum;
    tilingData_.mAL1Size = tilingRes.l1Param.stepM * tilingRes.basicBlock.baseM;
    tilingData_.kAL1Size = std::min(tilingRes.l1Param.stepKa * tilingRes.basicBlock.baseK, tilingRes.singleK);
    tilingData_.nBL1Size = tilingRes.l1Param.stepN * tilingRes.basicBlock.baseN;
    tilingData_.kBL1Size = std::min(tilingRes.l1Param.stepKb * tilingRes.basicBlock.baseK, tilingRes.singleK);
    tilingData_.groupSize = inputParams_.groupSize;
}

uint64_t QuantBatchMatmulV4RegBase::GetGroupNumBub(uint64_t kDimSize) const
{
    if (kDimSize == 0) {
        return 0;
    } else if (inputParams_.groupSize == 0) {
        return 1;
    } else if (kDimSize % inputParams_.groupSize == 0) {
        return kDimSize / inputParams_.groupSize;
    } else {
        return EXTRA_GROUP_NUM;
    }
}

uint64_t QuantBatchMatmulV4RegBase::GetBubSize(uint64_t orgNdim, uint64_t orgDdim, bool isWeightNz) const
{
    uint64_t kDimSize = (inputParams_.transB || isWeightNz) ? orgDdim : orgNdim;
    uint64_t nDimSize = (inputParams_.transB || isWeightNz) ? orgNdim : orgDdim;
    uint64_t sizeScale = (isWeightNz ? BUFF_NUM_4 : BUFF_NUM_2) * GetSizeByDataType(ge::DT_FLOAT16) * nDimSize;
    // transB的场景
    uint64_t blockSize = (uint64_t)ONE_BLK_SIZE / GetSizeByDataType(ge::DT_FLOAT16);
    uint64_t sizeWeightOut = (isWeightNz ? BUFF_NUM_4 : BUFF_NUM_2) * GetSizeByDataType(ge::DT_FLOAT8_E4M3FN) *
                             kDimSize * (nDimSize + 1);
    sizeScale = sizeScale * ops::CeilAlign(GetGroupNumBub(kDimSize), blockSize);
    uint64_t sizeOffset = inputParams_.hasAntiQuantOffset ? sizeScale : 0;
    uint64_t sizeWeightIn = (isWeightNz ? BUFF_NUM_4 : BUFF_NUM_2) * GetSizeByDataType(ge::DT_INT8) * kDimSize *
                            nDimSize;
    if (inputParams_.bDtype == ge::DT_FLOAT4_E2M1) {
        sizeWeightIn = sizeWeightIn / INT4_DTYPE_PARAM;
    }
    uint64_t result = static_cast<uint64_t>(sizeWeightIn) + sizeWeightOut + sizeScale + sizeOffset;
    if (isWeightNz) {
        result += static_cast<uint64_t>(VF_MASK_SIZE);
    }
    return result;
}

void QuantBatchMatmulV4RegBase::GetBubTilingA8W4(int64_t& nBubSize, int64_t& kBubSize) const
{
    const BasicBlockParam& tilingRes = tilingSolver_.GetTilingResult();
    int64_t kBl1Size = std::min(tilingRes.singleK, tilingRes.l1Param.stepKb * tilingRes.basicBlock.baseK);
    int64_t nBl1Size = std::min(tilingRes.singleN, tilingRes.l1Param.stepN * tilingRes.basicBlock.baseN);
    if (tilingRes.l1Param.B1BufferNum == BUFF_NUM_4) {
        int64_t alignSize = inputParams_.weightNz ? NZ_C0_SIZE : BLOCK_CUBE;
        if (inputParams_.transB && inputParams_.weightNz) {
            if (kBl1Size > alignSize) {
                nBubSize = nBl1Size;
                kBubSize = ops::CeilDiv(static_cast<int64_t>(kBl1Size / inputParams_.groupSize), BUFF_NUM_2) *
                           inputParams_.groupSize;
                kBubSize = ops::CeilAlign(kBubSize, alignSize);
            } else {
                nBubSize = ops::CeilDiv(nBl1Size, BUFF_NUM_2);
                kBubSize = kBl1Size;
            }
        } else {
            if (nBl1Size > alignSize) {
                nBubSize = ops::CeilAlign(ops::CeilDiv(nBl1Size, BUFF_NUM_2), alignSize);
                kBubSize = kBl1Size;
            } else {
                nBubSize = nBl1Size;
                kBubSize = ops::CeilDiv(static_cast<int64_t>(kBl1Size / inputParams_.groupSize), BUFF_NUM_2) *
                           inputParams_.groupSize;
            }
        }
    } else {
        GetBubTilingA8W4BySize(nBubSize, kBubSize, kBl1Size, nBl1Size);
    }
}

void QuantBatchMatmulV4RegBase::GetBubTilingA8W4BySize(int64_t& nBubSize, int64_t& kBubSize, int64_t& kBl1Size,
                                                       int64_t& nBl1Size) const
{
    // 若BL1不足最小载入量，则无需切分
    if (nBl1Size * kBl1Size <= MTE2_MIN_LOAD_SIZE_V100 &&
        GetBubSize(nBl1Size, kBl1Size, false) <= aicoreParams_.ubSize) {
        nBubSize = nBl1Size;
        kBubSize = kBl1Size;
        OP_LOGD(inputParams_.opName, "No need to split BL1, set nBubSize: %ld, kBubSize: %ld", nBubSize, kBubSize);
        return;
    }

    // default解
    kBubSize = kBl1Size;
    nBubSize = ops::CeilAlign(ops::CeilDiv(MTE2_MIN_LOAD_SIZE_V100, kBubSize), BLOCK_CUBE);
    nBubSize = std::min(nBubSize, nBl1Size);
    nBubSize = std::max(BLOCK_CUBE, nBubSize);
    // 若kbl1较大（如大于5300时），通过MTE2_MIN_LOAD_SIZE_V100反算出的nbub可能小于16，导致bub放大到16后超UB，
    // 此时无法保证内轴全载，仅保证最小载入量。
    if (GetBubSize(nBubSize, kBubSize, inputParams_.weightNz) > aicoreParams_.ubSize) {
        nBubSize = BLOCK_CUBE;
        kBubSize = std::min(MTE2_MIN_LOAD_SIZE_V100 / BLOCK_CUBE, kBl1Size);
    }

    if (kBl1Size % CACHE_LINE_V100 > 0) {
        OP_LOGD(inputParams_.opName, "kBl1 is not %ld aligned, use default UB tiling. nBubSize: %ld, kBubSize: %ld",
                CACHE_LINE_V100, nBubSize, kBubSize);
        return;
    }

    for (int64_t tmpKBub = kBl1Size; tmpKBub >= CACHE_LINE_V100; tmpKBub -= CACHE_LINE_V100) {
        for (int64_t tmpNBub = BLOCK_CUBE; tmpNBub <= nBl1Size; tmpNBub += BLOCK_CUBE) {
            // 前提条件：满足最小载入量且不超UB
            if (GetBubSize(tmpNBub, tmpKBub, false) > aicoreParams_.ubSize ||
                tmpNBub * tmpKBub < MTE2_MIN_LOAD_SIZE_V100) {
                continue;
            }
            // 优先选择n、k方向都整除的特解
            if (kBl1Size % tmpKBub == 0 && nBl1Size % tmpNBub == 0) {
                nBubSize = tmpNBub;
                kBubSize = tmpKBub;
                OP_LOGD(inputParams_.opName, "Find ideal UB tiling, nBubSize: %ld, kBubSize: %ld", nBubSize, kBubSize);
                return;
            }
        }
    }
    OP_LOGD(inputParams_.opName, "Use default UB tiling. nBubSize: %ld, kBubSize: %ld", nBubSize, kBubSize);
}

void QuantBatchMatmulV4RegBase::PrintCVTilingData(const bool debugLevel) const
{
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "%ld", DumpCVTilingDataToLog(debugLevel));
    } else {
        OPS_LOG_E(inputParams_.opName, "%ld", DumpCVTilingDataToLog(debugLevel));
    }
}

int64_t QuantBatchMatmulV4RegBase::DumpCVTilingDataToLog(const bool debugLevel) const
{
    std::stringstream ss;
    ss << "kAlign: " << tilingData_.kAlign << " kSize: " << tilingData_.kSize << " nSize: " << tilingData_.nSize
       << " mSize: " << tilingData_.mSize << " cubeNumBlocksN: " << static_cast<uint32_t>(tilingData_.cubeNumBlocksN)
       << " cubeNumBlocksM: " << static_cast<uint32_t>(tilingData_.cubeNumBlocksM)
       << " mTailTile/nTailTile: " << tilingData_.mTailTile << "/" << tilingData_.nTailTile
       << " mBaseTailSplitCnt/nBaseTailSplitCnt: " << tilingData_.mBaseTailSplitCnt << "/"
       << tilingData_.nBaseTailSplitCnt << " mTailMain/nTailMain: " << tilingData_.mTailMain << "/"
       << tilingData_.nTailMain << " nBubSize: " << tilingData_.nBubSize << " kBubSize: " << tilingData_.kBubSize
       << " mAL1Size: " << tilingData_.mAL1Size << " kAL1Size: " << tilingData_.kAL1Size
       << " nBL1Size: " << tilingData_.nBL1Size << " kBL1Size: " << tilingData_.kBL1Size
       << " AL1Pingpong: " << tilingData_.AL1Pingpong << " BL1Pingpong: " << tilingData_.BL1Pingpong;
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "tiling data: %s", ss.str().c_str());
    } else {
        OPS_LOG_E(inputParams_.opName, "tiling data: %s", ss.str().c_str());
    }
    PrintMatMulTiling();
    return 0;
}

ge::graphStatus QuantBatchMatmulV4RegBase::InstantiateTilingData()
{
    return CheckTilingDataCapacity(&tilingData_, sizeof(tilingData_));
}

void QuantBatchMatmulV4RegBase::PrintTilingData(bool debugLevel) { PrintCVTilingData(debugLevel); }

void QuantBatchMatmulV4RegBase::PrintMatMulTiling() const
{
    std::stringstream ss;
    auto& matmulTiling = tilingData_.matmulTiling;
    ss << "usedCoreNum " << matmulTiling.usedCoreNum << " M " << matmulTiling.M << " N " << matmulTiling.N << " Ka "
       << matmulTiling.Ka << " Kb " << matmulTiling.Kb << " singleCoreM " << matmulTiling.singleCoreM << " singleCoreN "
       << matmulTiling.singleCoreN << " singleCoreK " << matmulTiling.singleCoreK << " baseM " << matmulTiling.baseM
       << " baseN " << matmulTiling.baseN << " baseK " << matmulTiling.baseK << " depthA1 " << matmulTiling.depthA1
       << " depthB1 " << matmulTiling.depthB1 << " stepM " << matmulTiling.stepM << " stepN " << matmulTiling.stepN
       << " isBias " << matmulTiling.isBias << " transLength " << matmulTiling.transLength << " iterateOrder "
       << matmulTiling.iterateOrder << " shareMode " << matmulTiling.shareMode << " shareL1Size "
       << matmulTiling.shareL1Size << " shareL0CSize " << matmulTiling.shareL0CSize << " shareUbSize "
       << matmulTiling.shareUbSize << " batchM " << matmulTiling.batchM << " batchN " << matmulTiling.batchN
       << " stepKa " << matmulTiling.stepKa << " stepKb " << matmulTiling.stepKb << " dbL0A " << matmulTiling.dbL0A
       << " dbL0B " << matmulTiling.dbL0B << " dbL0C " << matmulTiling.dbL0C;

    OPS_LOG_I(inputParams_.opName, "matmul tiling: %s", ss.str().c_str());
}
} // namespace optiling

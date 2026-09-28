/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_weight_quant_swat_tiling_solver.cpp
 * \brief
 */

#include "quant_batch_matmul_v4_weight_quant_swat_tiling_solver.h"

#include <algorithm>
#include <limits>

#include "quant_batch_matmul_v4_tiling.h"

namespace {
constexpr uint64_t BLOCK_CUBE_SIZE = 16UL;
constexpr uint64_t NUM_TWO = 2UL;
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
constexpr uint64_t STEPK_THRESHOLD = 4UL;
constexpr uint64_t BASEM_BASEN_RATIO = 2UL;
constexpr uint64_t BASEK_LIMIT = 4095UL;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t MTE2_CACHELINE_SIZE = 128UL;
constexpr uint64_t TAIL_WINDOW_LEN = 4UL;
constexpr uint64_t SCALE_FACTOR_MAX = 4UL;
constexpr uint64_t L1_HALF_SIZE = 256UL * 1024UL;
constexpr uint64_t DATA_SIZE_UINT8 = 1UL;
constexpr uint64_t DATA_SIZE_FP32 = 4UL;
constexpr uint64_t VECTOR_REG_BYTES = 256UL;
constexpr uint64_t INT4_PACK_NUM = 2UL;
constexpr uint64_t K_ALIGN_SIZE_MX_L1 = 64UL;
constexpr uint64_t K_ALIGN_SIZE_MX_BLOCK = 32UL;
constexpr uint32_t ORDER_N = 1U;

static uint64_t CeilDiv(uint64_t lhs, uint64_t rhs) { return rhs == 0UL ? 0UL : (lhs + rhs - 1UL) / rhs; }

static uint64_t Align(uint64_t value, uint64_t align) { return align == 0UL ? value : CeilDiv(value, align) * align; }

static uint64_t FloorAlign(uint64_t value, uint64_t align) { return align == 0UL ? value : value / align * align; }
} // namespace

namespace optiling {
using SwatTilingData = qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData;

WeightQuantMxSwatTilingSolver::WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback)
    : targetL1BufferNum_(targetL1BufferNum), allowConservativeFallback_(allowConservativeFallback)
{}

bool WeightQuantMxSwatTilingSolver::Solve(const WeightQuantMxSwatPlatformParam& platform,
                                          const WeightQuantMxSwatShapeParam& shape, uint64_t groupSize, bool hasBias,
                                          bool hasX1Scale, bool hasX2Scale, bool weightNz, ge::DataType yDtype,
                                          SwatTilingData& tilingData, std::string& reason)
{
    if (!Init(platform, shape, reason)) {
        return false;
    }
    hasBias_ = hasBias;
    weightNz_ = weightNz;
    biasDataSize_ = GetBiasDataSize(yDtype);
    bool foundTiling = CalcBasicBlock(reason);
    if (foundTiling) {
        OptimizeEdgeBasicBlock();
        CalcTailBasicBlock();
        foundTiling = CalcPathSpecificL1(reason) && ValidateTilingResult();
    }
    if (!foundTiling && (!allowConservativeFallback_ || !CalcConservativeTiling(reason))) {
        return false;
    }
    BuildTilingData(groupSize, hasBias, hasX1Scale, hasX2Scale, weightNz, yDtype, tilingData);
    return true;
}

bool WeightQuantMxSwatTilingSolver::CalcConservativeTiling(std::string& reason)
{
    runInfo_ = {};
    baseM_ = BLOCK_CUBE_SIZE;
    baseN_ = BLOCK_CUBE_SIZE;
    runInfo_.baseK = std::min(kSize_, K_ALIGN_SIZE_MX_L1);
    if (!IsL0Feasible(baseM_, baseN_, runInfo_.baseK)) {
        reason = "minimum SWAT base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    CalcTailCounters();
    CalcTailBasicBlock();
    if (!CalcPathSpecificL1(reason) || !ValidateTilingResult()) {
        reason = "minimum SWAT base shape cannot satisfy L1/UB capacity";
        return false;
    }
    return true;
}

bool WeightQuantMxSwatTilingSolver::Init(const WeightQuantMxSwatPlatformParam& platform,
                                         const WeightQuantMxSwatShapeParam& shape, std::string& reason)
{
    if (targetL1BufferNum_ != DB_SIZE && targetL1BufferNum_ != L1_FOUR_BUFFER) {
        reason = "target L1 buffer count must be 2 or 4";
        return false;
    }
    if (shape.m == 0UL || shape.n == 0UL || shape.k == 0UL) {
        reason = "m, n, and k must be greater than zero";
        return false;
    }
    if ((shape.k % matmul_v4::K_ALIGN_SIZE_MX) != 0UL) {
        reason = "k must be aligned to 8";
        return false;
    }
    if (shape.m > std::numeric_limits<uint32_t>::max() || shape.n > std::numeric_limits<uint32_t>::max() ||
        shape.k > std::numeric_limits<uint32_t>::max()) {
        reason = "m, n, and k must not exceed UINT32_MAX";
        return false;
    }

    if (platform.aicNum == 0UL) {
        reason = "AI Core count must be greater than zero";
        return false;
    }
    if (platform.ubSize == 0UL || platform.l1Size == 0UL || platform.l0aSize == 0UL || platform.l0bSize == 0UL ||
        platform.l0cSize == 0UL) {
        reason = "UB, L1, L0A, L0B, and L0C sizes must be greater than zero";
        return false;
    }

    mSize_ = shape.m;
    nSize_ = shape.n;
    kSize_ = shape.k;
    platform_ = platform;
    aicNum_ = platform.aicNum;
    runInfo_ = {};
    return true;
}

bool WeightQuantMxSwatTilingSolver::CalcBasicBlock(std::string& reason)
{
    baseM_ = Align(std::min(mSize_, BASIC_BLOCK_SIZE_256), BLOCK_CUBE_SIZE);
    baseN_ = Align(std::min(nSize_, BASIC_BLOCK_SIZE_256), BLOCK_CUBE_SIZE);
    runInfo_.baseK = Align(std::min(kSize_, BASIC_BLOCK_SIZE_128), matmul_v4::K_ALIGN_SIZE_MX);

    uint64_t blockNum = CeilDiv(mSize_, baseM_) * CeilDiv(nSize_, baseN_);
    if (blockNum < aicNum_) {
        AdjustBasicBlock();
    }

    if (baseM_ == 0UL || baseN_ == 0UL || runInfo_.baseK == 0UL) {
        reason = "baseM, baseN, and baseK must be non-zero";
        return false;
    }
    if (!IsL0Feasible(baseM_, baseN_, runInfo_.baseK)) {
        reason = "base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    CalcTailCounters();
    return true;
}

void WeightQuantMxSwatTilingSolver::AdjustBasicBlock()
{
    uint64_t mMaxTile = CeilDiv(mSize_, BLOCK_CUBE_SIZE);
    uint64_t nMaxTile = CeilDiv(nSize_, BLOCK_CUBE_SIZE);
    uint64_t tempBaseM = baseM_;
    uint64_t tempBaseN = baseN_;

    uint64_t mCnt = std::max<uint64_t>(1UL, CeilDiv(mSize_, baseM_));
    uint64_t nCnt = std::max<uint64_t>(1UL, CeilDiv(nSize_, baseN_));
    if (mMaxTile > nMaxTile) {
        tempBaseN = Align(CeilDiv(nSize_, nCnt), BLOCK_CUBE_SIZE);
        nCnt = std::max<uint64_t>(1UL, CeilDiv(nSize_, tempBaseN));
        mCnt = std::max<uint64_t>(1UL, aicNum_ / nCnt);
        tempBaseM = Align(CeilDiv(mSize_, mCnt), BLOCK_CUBE_SIZE);
    } else {
        tempBaseM = Align(CeilDiv(mSize_, mCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(mSize_, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, aicNum_ / mCnt);
        tempBaseN = Align(CeilDiv(nSize_, nCnt), BLOCK_CUBE_SIZE);
    }

    mCnt = std::max<uint64_t>(1UL, CeilDiv(mSize_, tempBaseM));
    nCnt = std::max<uint64_t>(1UL, CeilDiv(nSize_, tempBaseN));
    while (tempBaseN > tempBaseM * BASEM_BASEN_RATIO && nCnt < aicNum_ / NUM_TWO && tempBaseN != BLOCK_CUBE_SIZE) {
        nCnt *= NUM_TWO;
        mCnt = std::max<uint64_t>(1UL, aicNum_ / nCnt);
        tempBaseM = Align(CeilDiv(mSize_, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(nSize_, nCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(mSize_, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(nSize_, tempBaseN));
    }
    while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO && mCnt < aicNum_ / NUM_TWO && tempBaseM != BLOCK_CUBE_SIZE) {
        mCnt *= NUM_TWO;
        nCnt = std::max<uint64_t>(1UL, aicNum_ / mCnt);
        tempBaseM = Align(CeilDiv(mSize_, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(nSize_, nCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(mSize_, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(nSize_, tempBaseN));
    }

    uint64_t kAlignValue = Align(kSize_, BASIC_BLOCK_SIZE_128);
    uint64_t kMaxValue = (platform_.l0aSize / DB_SIZE) / std::max(tempBaseM, tempBaseN);
    kMaxValue = FloorAlign(kMaxValue, BASIC_BLOCK_SIZE_128);
    if (kMaxValue >= BASIC_BLOCK_SIZE_128 && IsL0Feasible(tempBaseM, tempBaseN, std::min(kAlignValue, kMaxValue))) {
        baseM_ = tempBaseM;
        baseN_ = tempBaseN;
        runInfo_.baseK = std::min(kAlignValue, kMaxValue);
        runInfo_.baseK = runInfo_.baseK > BASEK_LIMIT ? Align(runInfo_.baseK / NUM_TWO, BASIC_BLOCK_SIZE_256) :
                                                        runInfo_.baseK;
    }
}

// Derives the base tile counters from the shape and the solved base block; mirrors the
// device scheduler construction-time counting.
void QuantBatchMatmulV4SwatTailTiling::CalcTailCounters()
{
    mCnt_ = CeilDiv(mSize_, baseM_);
    nCnt_ = CeilDiv(nSize_, baseN_);
    totalCnt_ = mCnt_ * nCnt_;
    tailBlockCnt_ = totalCnt_ % aicNum_;
    mTailSize_ = mSize_ - (mCnt_ - 1UL) * baseM_;
    nTailSize_ = nSize_ - (nCnt_ - 1UL) * baseN_;
}

// Tail merge: repack the trailing window rows at a smaller aligned pitch so near-empty
// tail rows waste less padded compute. The merge moves tail-row origins off the base
// pitch, so require the inner (K) axis to be cache-line aligned (fp8 A rows are k
// bytes). The N merge additionally requires baseN_ to be aligned to the configured
// granularity so the aligned pitch can never exceed baseN_ (NZ: 32, the fractal
// boundary).
void QuantBatchMatmulV4SwatTailTiling::OptimizeEdgeBasicBlock()
{
    if (mCnt_ == 1UL && nCnt_ == 1UL) {
        return;
    }

    bool isInnerAxisAlign = (kSize_ * DATA_SIZE_UINT8) % MTE2_CACHELINE_SIZE == 0UL;
    uint64_t mTailSize = mSize_ % baseM_;
    if (mCnt_ > 1UL && mTailSize > 0UL && isInnerAxisAlign) {
        uint64_t baseTailCntMax = std::min((baseM_ - mTailSize) / BLOCK_CUBE_SIZE, mCnt_);
        uint64_t windowSize = std::min(TAIL_WINDOW_LEN, mCnt_);
        uint64_t mainWindowNum = mCnt_ / windowSize - 1UL;
        uint64_t tailWindowSize = mCnt_ - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * baseM_;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = Align(CeilDiv(mergeLen * baseM_ + mTailSize, mergeLen + 1UL), BLOCK_CUBE_SIZE);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * baseM_ + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                mTailMain_ = newTailMain;
                mBaseTailSplitCnt_ = mergeLen + 1UL;
            }
        }
    }

    uint64_t nTailSize = nSize_ % baseN_;
    bool nMergeAllowed = isInnerAxisAlign && (baseN_ % nMergeAlign_ == 0UL);
    if (nCnt_ > 1UL && nTailSize > 0UL && nMergeAllowed) {
        uint64_t baseTailCntMax = std::min((baseN_ - nTailSize) / nMergeAlign_, nCnt_);
        uint64_t windowSize = std::min(TAIL_WINDOW_LEN, nCnt_);
        uint64_t mainWindowNum = nCnt_ / windowSize - 1UL;
        uint64_t tailWindowSize = nCnt_ - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * baseN_;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = Align(CeilDiv(mergeLen * baseN_ + nTailSize, mergeLen + 1UL), nMergeAlign_);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * baseN_ + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                nTailMain_ = newTailMain;
                nBaseTailSplitCnt_ = mergeLen + 1UL;
            }
        }
    }
}

// Tail split: split the global tail tiles into mTailTile_ x nTailTile_ sub-tiles to
// keep idle cores busy, growing the split factors while the resulting tail tile count
// stays within aicNum_. The N axis never splits when disallowed (NZ: split sub-tile
// origins are only 16-aligned, but NZ needs 32).
void QuantBatchMatmulV4SwatTailTiling::CalcTailBasicBlock()
{
    if (tailBlockCnt_ == 0UL) {
        return;
    }

    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    uint64_t& preSplitValid = mTailSize_ >= nTailSize_ ? mTile : nTile;
    uint64_t& secSplitValid = mTailSize_ >= nTailSize_ ? nTile : mTile;
    uint64_t mTileMax = CeilDiv(baseM_, BLOCK_CUBE_SIZE);
    uint64_t nTileMax = nSplitAllowed_ ? CeilDiv(baseN_, BLOCK_CUBE_SIZE) : 1UL;
    uint64_t preSplitMax = mTailSize_ >= nTailSize_ ? mTileMax : nTileMax;
    uint64_t secSplitMax = mTailSize_ >= nTailSize_ ? nTileMax : mTileMax;
    bool splitMFirst = mTailSize_ >= nTailSize_;
    bool updated = true;
    while (updated) {
        updated = false;
        uint64_t currentUsedCoreNum = CalUsedCoreNum(mTile, nTile);
        uint64_t preCandidateM = splitMFirst ? preSplit + 1UL : secSplit;
        uint64_t preCandidateN = splitMFirst ? secSplit : preSplit + 1UL;
        uint64_t preCandidateUsedCoreNum = CalUsedCoreNum(preCandidateM, preCandidateN);
        if (preSplit < preSplitMax && preCandidateUsedCoreNum <= aicNum_ &&
            preCandidateUsedCoreNum > currentUsedCoreNum) {
            preSplitValid = ++preSplit;
            updated = true;
            currentUsedCoreNum = preCandidateUsedCoreNum;
        }
        uint64_t secCandidateM = splitMFirst ? preSplit : secSplit + 1UL;
        uint64_t secCandidateN = splitMFirst ? secSplit + 1UL : preSplit;
        uint64_t secCandidateUsedCoreNum = CalUsedCoreNum(secCandidateM, secCandidateN);
        if (secSplit < secSplitMax && secCandidateUsedCoreNum <= aicNum_ &&
            secCandidateUsedCoreNum > currentUsedCoreNum) {
            secSplitValid = ++secSplit;
            updated = true;
        }
    }

    mTailTile_ = mTile;
    nTailTile_ = nTile;
}

// Launch core count: every AIC when the base tiles cover them, otherwise the
// split-aware tail tile total (the device scheduler's GetTileCount).
uint32_t QuantBatchMatmulV4SwatTailTiling::CalcLaunchCoreNum() const
{
    if (totalCnt_ >= aicNum_) {
        return static_cast<uint32_t>(aicNum_);
    }
    return static_cast<uint32_t>(CalUsedCoreNum(mTailTile_, nTailTile_));
}

bool WeightQuantMxSwatTilingSolver::CalcPathSpecificL1(std::string& reason)
{
    uint64_t maxStepK = std::min(STEPK_THRESHOLD, CeilDiv(kSize_, runInfo_.baseK));
    for (uint64_t stepK = maxStepK; stepK > 0UL; --stepK) {
        uint64_t kBl1Size = std::min(kSize_, stepK * runInfo_.baseK);
        uint64_t nBl1Size = std::min(nSize_, baseN_);
        uint64_t nBubSize = 0UL;
        uint64_t kBubSize = 0UL;
        if (!FindBubSize(nBl1Size, kBl1Size, nBubSize, kBubSize)) {
            continue;
        }

        uint64_t maxScaleFactor = CalcMaxScaleFactor(stepK);
        for (uint64_t scaleFactor = maxScaleFactor; scaleFactor > 0UL; --scaleFactor) {
            uint64_t tileShapeKL1 = stepK * runInfo_.baseK;
            uint64_t tileShapeScaleKL1 = tileShapeKL1 * scaleFactor;
            if (IsL1Feasible(tileShapeKL1, tileShapeScaleKL1)) {
                runInfo_.tileShapeKL1 = tileShapeKL1;
                runInfo_.tileShapeScaleKL1 = tileShapeScaleKL1;
                runInfo_.nBubSize = nBubSize;
                runInfo_.kBubSize = kBubSize;
                return true;
            }
        }
    }
    reason = "cannot satisfy L1 and path-specific UB capacity constraints";
    return false;
}

uint64_t WeightQuantMxSwatTilingSolver::CalcMaxScaleFactor(uint64_t stepK) const
{
    uint64_t kL1Size = stepK * runInfo_.baseK;
    return std::max<uint64_t>(1UL, std::min(SCALE_FACTOR_MAX, CeilDiv(kSize_, kL1Size)));
}

bool WeightQuantMxSwatTilingSolver::ValidateTilingResult() const
{
    bool hasValidTileShape = baseM_ > 0UL && baseN_ > 0UL && runInfo_.baseK > 0UL &&
                             runInfo_.baseK % matmul_v4::K_ALIGN_SIZE_MX == 0UL && runInfo_.tileShapeKL1 > 0UL &&
                             runInfo_.tileShapeKL1 % runInfo_.baseK == 0UL && runInfo_.tileShapeScaleKL1 > 0UL &&
                             runInfo_.tileShapeScaleKL1 % runInfo_.tileShapeKL1 == 0UL;
    if (!hasValidTileShape) {
        return false;
    }
    uint64_t nBl1Size = std::min(nSize_, baseN_);
    uint64_t kBl1Size = std::min(kSize_, runInfo_.tileShapeKL1);
    uint64_t expectedN = 0UL;
    uint64_t expectedK = 0UL;
    bool hasValidBub = FindBubSize(nBl1Size, kBl1Size, expectedN, expectedK);
    return IsL0Feasible(baseM_, baseN_, runInfo_.baseK) &&
           IsL1Feasible(runInfo_.tileShapeKL1, runInfo_.tileShapeScaleKL1) && hasValidBub &&
           runInfo_.nBubSize == expectedN && runInfo_.kBubSize == expectedK;
}

bool WeightQuantMxSwatTilingSolver::IsL0Feasible(uint64_t baseM, uint64_t baseN, uint64_t baseK) const
{
    uint64_t a2Size = baseM * baseK * DB_SIZE;
    uint64_t b2Size = baseN * baseK * DB_SIZE;
    uint64_t cSize = baseM * baseN * DATA_SIZE_FP32;
    return a2Size <= platform_.l0aSize && b2Size <= platform_.l0bSize && cSize <= platform_.l0cSize;
}

bool WeightQuantMxSwatTilingSolver::IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const
{
    if (platform_.l1Size < L1_HALF_SIZE) {
        return false;
    }
    uint64_t kL1SizeAligned = Align(tileShapeKL1, K_ALIGN_SIZE_MX_L1);
    uint64_t scaleKL1SizeAligned = Align(tileShapeScaleKL1, K_ALIGN_SIZE_MX_L1);
    uint64_t aL1Size = baseM_ * kL1SizeAligned * DATA_SIZE_UINT8;
    uint64_t bL1Size = baseN_ * kL1SizeAligned * DATA_SIZE_UINT8;
    uint64_t scaleAL1Size = baseM_ * scaleKL1SizeAligned * DATA_SIZE_UINT8 / matmul_v4::MX_GROUP_SIZE;
    uint64_t scaleBL1Size = baseN_ * scaleKL1SizeAligned * DATA_SIZE_UINT8 / matmul_v4::MX_GROUP_SIZE;
    uint64_t biasL1Size = hasBias_ ? Align(baseN_, BLOCK_CUBE_SIZE) * biasDataSize_ : 0UL;
    uint64_t buffersPerHalf = targetL1BufferNum_ / NUM_TWO;
    uint64_t halfL1Use = buffersPerHalf * (aL1Size + bL1Size + biasL1Size) + scaleAL1Size + scaleBL1Size;
    // Kernel buffer 1 starts at the fixed 256 KiB boundary, so the shorter physical half sets the limit.
    uint64_t halfL1Limit = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE);
    return halfL1Use <= halfL1Limit;
}

bool WeightQuantMxSwatTilingSolver::IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const
{
    return nBubSize > 0UL && kBubSize > 0UL && kBubSize % matmul_v4::K_ALIGN_SIZE_MX == 0UL &&
           GetBubSize(targetL1BufferNum_, nBubSize, kBubSize) <= platform_.ubSize;
}

void WeightQuantMxSwatTilingSolver::BuildTilingData(uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale,
                                                    bool weightNz, ge::DataType yDtype,
                                                    SwatTilingData& tilingData) const
{
    tilingData = {};
    tilingData.m = static_cast<uint32_t>(mSize_);
    tilingData.n = static_cast<uint32_t>(nSize_);
    tilingData.k = static_cast<uint32_t>(kSize_);
    tilingData.baseM = static_cast<uint32_t>(baseM_);
    tilingData.baseN = static_cast<uint32_t>(baseN_);
    tilingData.baseK = static_cast<uint32_t>(runInfo_.baseK);
    tilingData.tileShapeKL1 = static_cast<uint32_t>(runInfo_.tileShapeKL1);
    tilingData.tileShapeScaleKL1 = static_cast<uint32_t>(runInfo_.tileShapeScaleKL1);
    tilingData.usedCoreNum = CalcLaunchCoreNum();
    tilingData.cubeNumBlocksM = static_cast<uint32_t>(mCnt_);
    tilingData.cubeNumBlocksN = static_cast<uint32_t>(nCnt_);
    tilingData.iterateOrder = ORDER_N;
    tilingData.mTailTile = static_cast<uint32_t>(mTailTile_);
    tilingData.nTailTile = static_cast<uint32_t>(nTailTile_);
    tilingData.mBaseTailSplitCnt = static_cast<uint32_t>(mBaseTailSplitCnt_);
    tilingData.nBaseTailSplitCnt = static_cast<uint32_t>(nBaseTailSplitCnt_);
    tilingData.mTailMain = static_cast<uint32_t>(mTailMain_);
    tilingData.nTailMain = static_cast<uint32_t>(nTailMain_);
    tilingData.nBubSize = static_cast<uint32_t>(runInfo_.nBubSize);
    tilingData.kBubSize = static_cast<uint32_t>(runInfo_.kBubSize);
    tilingData.groupSize = static_cast<uint32_t>(groupSize);
    tilingData.hasBias = static_cast<uint32_t>(hasBias);
    tilingData.hasX1Scale = static_cast<uint32_t>(hasX1Scale);
    tilingData.hasX2Scale = static_cast<uint32_t>(hasX2Scale);
    tilingData.weightNz = static_cast<uint32_t>(weightNz);
    tilingData.yDtype = static_cast<uint32_t>(yDtype);
    tilingData.l1BufferNum = static_cast<uint32_t>(targetL1BufferNum_);
}

bool WeightQuantMxSwatTilingSolver::FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize,
                                                uint64_t& kBubSize) const
{
    nBubSize = nBl1Size;
    if (weightNz_) {
        kBubSize = FindKOnlyBubSize(nBubSize, kBl1Size);
        return kBubSize > 0UL;
    }

    kBubSize = kBl1Size;
    if (targetL1BufferNum_ == L1_FOUR_BUFFER && nBl1Size > BLOCK_CUBE_SIZE) {
        nBubSize = Align(CeilDiv(nBl1Size, NUM_TWO), BLOCK_CUBE_SIZE);
    }
    return IsBubTilingValid(nBubSize, kBubSize);
}

uint64_t WeightQuantMxSwatTilingSolver::FindKOnlyBubSize(uint64_t nBubSize, uint64_t kBl1Size) const
{
    if (kBl1Size <= K_ALIGN_SIZE_MX_L1) {
        return IsBubTilingValid(nBubSize, kBl1Size) ? kBl1Size : 0UL;
    }
    uint64_t minK = Align(CeilDiv(kBl1Size, NUM_TWO), K_ALIGN_SIZE_MX_L1);
    if (minK >= kBl1Size || (minK % matmul_v4::K_ALIGN_SIZE_MX) != 0UL) {
        return 0UL;
    }
    return IsBubTilingValid(nBubSize, minK) ? minK : 0UL;
}

uint64_t WeightQuantMxSwatTilingSolver::GetBubSize(uint64_t bufferNum, uint64_t nDimSize, uint64_t kDimSize) const
{
    uint64_t nDimAlign = Align(nDimSize, BLOCK_CUBE_SIZE);
    uint64_t kDimBlockAlign = Align(kDimSize, K_ALIGN_SIZE_MX_BLOCK);
    uint64_t kDimL1Align = Align(kDimSize, K_ALIGN_SIZE_MX_L1);
    uint64_t sizeWeightIn = 0UL;
    uint64_t sizeWeightOut = 0UL;
    if (weightNz_) {
        sizeWeightIn = bufferNum * DATA_SIZE_UINT8 * nDimAlign * kDimBlockAlign / INT4_PACK_NUM;
        sizeWeightOut = bufferNum * DATA_SIZE_UINT8 * nDimAlign * kDimL1Align;
    } else {
        sizeWeightIn = bufferNum * DATA_SIZE_UINT8 * nDimSize * kDimL1Align / INT4_PACK_NUM;
        sizeWeightOut = bufferNum * DATA_SIZE_UINT8 * (nDimAlign + 1UL) * kDimL1Align;
    }
    uint64_t sizeBias = 0UL;
    if (hasBias_) {
        uint64_t biasVectorElements = VECTOR_REG_BYTES / biasDataSize_;
        // The prologue keeps a complete baseN bias tile even when ND weight conversion is split along N.
        uint64_t singleBiasBufferSize = Align(baseN_, biasVectorElements) * biasDataSize_;
        sizeBias = NUM_TWO * bufferNum * singleBiasBufferSize;
    }
    return sizeWeightIn + sizeWeightOut + sizeBias;
}

uint64_t WeightQuantMxSwatTilingSolver::GetBiasDataSize(ge::DataType yDtype)
{
    switch (yDtype) {
        case ge::DT_FLOAT:
            return DATA_SIZE_FP32;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return DATA_SIZE_UINT8 * NUM_TWO;
        default:
            return DATA_SIZE_FP32;
    }
}

uint64_t QuantBatchMatmulV4SwatTailTiling::CalUsedCoreNum(uint64_t mTile, uint64_t nTile) const
{
    uint64_t usedCoreNum = 0UL;
    uint64_t baseRoundTileNum = totalCnt_ - tailBlockCnt_;
    for (uint64_t tailIdx = 0UL; tailIdx < tailBlockCnt_; ++tailIdx) {
        uint64_t mTileIdx = 0UL;
        uint64_t nTileIdx = 0UL;
        GetLogicalTileCoord(baseRoundTileNum + tailIdx, mTileIdx, nTileIdx);
        usedCoreNum += CalcValidSplitCount(GetSingleCoreM(mTileIdx), GetSingleCoreN(nTileIdx), mTile, nTile);
    }
    return usedCoreNum;
}

uint64_t QuantBatchMatmulV4SwatTailTiling::CalcValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN,
                                                               uint64_t mTile, uint64_t nTile) const
{
    uint64_t singleCoreMSplit = Align(CeilDiv(singleCoreM, mTile), BLOCK_CUBE_SIZE);
    uint64_t singleCoreNSplit = Align(CeilDiv(singleCoreN, nTile), BLOCK_CUBE_SIZE);
    uint64_t validM = std::min(mTile, CeilDiv(singleCoreM, singleCoreMSplit));
    uint64_t validN = std::min(nTile, CeilDiv(singleCoreN, singleCoreNSplit));
    return validM * validN;
}

void QuantBatchMatmulV4SwatTailTiling::GetLogicalTileCoord(uint64_t tileIdx, uint64_t& mTileIdx,
                                                           uint64_t& nTileIdx) const
{
    uint64_t mCoreNum = std::min(TAIL_WINDOW_LEN, mCnt_);
    uint64_t mainRow = mCnt_ / mCoreNum - 1UL;
    uint64_t mTailCoreNum = mCnt_ - mCoreNum * mainRow;
    uint64_t rowIdx = tileIdx / (mCoreNum * nCnt_);
    if (rowIdx < mainRow) {
        uint64_t localTileIdx = tileIdx - rowIdx * mCoreNum * nCnt_;
        mTileIdx = rowIdx * mCoreNum + localTileIdx % mCoreNum;
        nTileIdx = (localTileIdx / mCoreNum) % nCnt_;
    } else {
        rowIdx = mainRow;
        uint64_t tailIdx = tileIdx - mainRow * mCoreNum * nCnt_;
        mTileIdx = mainRow * mCoreNum + tailIdx % mTailCoreNum;
        nTileIdx = (tailIdx / mTailCoreNum) % nCnt_;
    }
    if ((rowIdx & 1UL) != 0UL) {
        nTileIdx = nCnt_ - 1UL - nTileIdx;
    }
}

uint64_t QuantBatchMatmulV4SwatTailTiling::GetSingleCoreM(uint64_t mTileIdx) const
{
    uint64_t mBaseNormCnt = mCnt_ - mBaseTailSplitCnt_;
    if (mTileIdx >= mBaseNormCnt) {
        uint64_t mMergeSize = mSize_ - mBaseNormCnt * baseM_;
        uint64_t mBaseTailMain = mBaseTailSplitCnt_ == 1UL ? mMergeSize : mTailMain_;
        uint64_t mBaseTailLast = mMergeSize - (mBaseTailSplitCnt_ - 1UL) * mBaseTailMain;
        return mTileIdx < mCnt_ - 1UL ? mBaseTailMain : mBaseTailLast;
    }
    return baseM_;
}

uint64_t QuantBatchMatmulV4SwatTailTiling::GetSingleCoreN(uint64_t nTileIdx) const
{
    uint64_t nBaseNormCnt = nCnt_ - nBaseTailSplitCnt_;
    if (nTileIdx >= nBaseNormCnt) {
        uint64_t nMergeSize = nSize_ - nBaseNormCnt * baseN_;
        uint64_t nBaseTailMain = nBaseTailSplitCnt_ == 1UL ? nMergeSize : nTailMain_;
        uint64_t nBaseTailLast = nMergeSize - (nBaseTailSplitCnt_ - 1UL) * nBaseTailMain;
        return nTileIdx < nCnt_ - 1UL ? nBaseTailMain : nBaseTailLast;
    }
    return baseN_;
}
} // namespace optiling

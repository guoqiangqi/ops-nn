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
#include <cmath>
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
constexpr uint64_t UB_IN_ALIGN_64 = 64UL;
constexpr uint64_t ONE_BLK_SIZE_ELE = 32UL;
constexpr uint64_t SCALE_TYPE_BYTES = 2UL;
constexpr uint64_t SCALE_MASK_BYTES = 32UL;
constexpr uint64_t NZ_SLOT_ALIGN_64 = 64UL;

// Rebalance model knobs (matmul_v3 GetRebalanceBlock values; platform data is the v100
// set the retired per-group BasicTiling solver was calibrated with).
constexpr uint64_t BASIC_BLOCK_K_128_BYTE = 128UL;
constexpr uint64_t BASIC_BLOCK_K_256_BYTE = 256UL;
constexpr uint64_t BASIC_BLOCK_K_512_BYTE = 512UL;
constexpr uint64_t L2_SIZE_V100 = 33554432UL;
constexpr uint64_t CUBE_ELEM_FP8 = 8192UL;
constexpr uint64_t MIN_TAIL_BLOCK_SIZE = 4096UL;
constexpr double BALANCE_RATE_EDGE = 0.9;
constexpr double CUBE_BOUND_RATIO = 0.85;
constexpr double REBALANCE_EPSILON = 1e-9;
// Keeps the 512B K-inner chunk in L1 at the M-side start (256 would force the K window
// down to 128); also what the rebalance L1 bound yields on the 524032-byte L1.
constexpr uint64_t BASE_M_START_PERGROUP = 240UL;

static uint64_t CeilDiv(uint64_t lhs, uint64_t rhs) { return rhs == 0UL ? 0UL : (lhs + rhs - 1UL) / rhs; }

static uint64_t Align(uint64_t value, uint64_t align) { return align == 0UL ? value : CeilDiv(value, align) * align; }

static uint64_t FloorAlign(uint64_t value, uint64_t align) { return align == 0UL ? value : value / align * align; }
} // namespace

namespace optiling {
using SwatTilingData = qbmmv4_tiling::QuantBatchMatmulV4WeightQuantSwatTilingData;

WeightQuantSwatTilingSolver::WeightQuantSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback)
    : targetL1BufferNum_(targetL1BufferNum), allowConservativeFallback_(allowConservativeFallback)
{}

WeightQuantMxSwatTilingSolver::WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback)
    : WeightQuantSwatTilingSolver(targetL1BufferNum, allowConservativeFallback)
{}

bool WeightQuantSwatTilingSolver::Solve(const WeightQuantSwatPlatformParam& platform,
                                        const WeightQuantSwatShapeParam& shape, uint64_t groupSize, bool hasBias,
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
    runInfo_.baseM = BLOCK_CUBE_SIZE;
    runInfo_.baseN = BLOCK_CUBE_SIZE;
    runInfo_.baseK = std::min(shape_.k, K_ALIGN_SIZE_MX_L1);
    if (!IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK)) {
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

// MX scenario alignment knobs: baseN on the 16 cube grid, baseK on the MX K granularity and
// the K refinement rounded to 128-block multiples.
uint64_t WeightQuantMxSwatTilingSolver::GetBaseNAlign() const { return BLOCK_CUBE_SIZE; }

uint64_t WeightQuantMxSwatTilingSolver::GetBaseKAlign() const { return matmul_v4::K_ALIGN_SIZE_MX; }

uint64_t WeightQuantMxSwatTilingSolver::GetAdjustKGranularity() const { return BASIC_BLOCK_SIZE_128; }

bool WeightQuantSwatTilingSolver::Init(const WeightQuantSwatPlatformParam& platform,
                                       const WeightQuantSwatShapeParam& shape, std::string& reason)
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

    shape_ = shape;
    platform_ = platform;
    runInfo_ = {};
    return true;
}

bool WeightQuantSwatTilingSolver::CalcBasicBlock(std::string& reason)
{
    runInfo_.baseM = Align(std::min(shape_.m, BASIC_BLOCK_SIZE_256), BLOCK_CUBE_SIZE);
    runInfo_.baseN = Align(std::min(shape_.n, BASIC_BLOCK_SIZE_256), GetBaseNAlign());
    runInfo_.baseK = Align(std::min(shape_.k, BASIC_BLOCK_SIZE_128), GetBaseKAlign());

    uint64_t blockNum = CeilDiv(shape_.m, runInfo_.baseM) * CeilDiv(shape_.n, runInfo_.baseN);
    if (blockNum < platform_.aicNum) {
        AdjustBasicBlock();
    }

    return FinalizeBasicBlock(reason);
}

bool WeightQuantSwatTilingSolver::FinalizeBasicBlock(std::string& reason)
{
    if (runInfo_.baseM == 0UL || runInfo_.baseN == 0UL || runInfo_.baseK == 0UL) {
        reason = "baseM, baseN, and baseK must be non-zero";
        return false;
    }
    if (!IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK)) {
        reason = "base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    CalcTailCounters();
    return true;
}

void WeightQuantSwatTilingSolver::AdjustBasicBlock()
{
    uint64_t mMaxTile = CeilDiv(shape_.m, BLOCK_CUBE_SIZE);
    uint64_t nMaxTile = CeilDiv(shape_.n, BLOCK_CUBE_SIZE);
    uint64_t tempBaseM = runInfo_.baseM;
    uint64_t tempBaseN = runInfo_.baseN;

    uint64_t mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, runInfo_.baseM));
    uint64_t nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, runInfo_.baseN));
    if (mMaxTile > nMaxTile) {
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), GetBaseNAlign());
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
        mCnt = std::max<uint64_t>(1UL, platform_.aicNum / nCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
    } else {
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, platform_.aicNum / mCnt);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), GetBaseNAlign());
    }

    mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
    nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    while (tempBaseN > tempBaseM * BASEM_BASEN_RATIO && nCnt < platform_.aicNum / NUM_TWO &&
           tempBaseN != BLOCK_CUBE_SIZE) {
        nCnt *= NUM_TWO;
        mCnt = std::max<uint64_t>(1UL, platform_.aicNum / nCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), GetBaseNAlign());
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    }
    while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO && mCnt < platform_.aicNum / NUM_TWO &&
           tempBaseM != BLOCK_CUBE_SIZE) {
        mCnt *= NUM_TWO;
        nCnt = std::max<uint64_t>(1UL, platform_.aicNum / mCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), GetBaseNAlign());
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    }

    uint64_t kAlignValue = Align(shape_.k, GetAdjustKGranularity());
    uint64_t kMaxValue = (platform_.l0aSize / DB_SIZE) / std::max(tempBaseM, tempBaseN);
    kMaxValue = FloorAlign(kMaxValue, BASIC_BLOCK_SIZE_128);
    if (kMaxValue >= BASIC_BLOCK_SIZE_128 && IsL0Feasible(tempBaseM, tempBaseN, std::min(kAlignValue, kMaxValue))) {
        runInfo_.baseM = tempBaseM;
        runInfo_.baseN = tempBaseN;
        runInfo_.baseK = std::min(kAlignValue, kMaxValue);
        runInfo_.baseK = runInfo_.baseK > BASEK_LIMIT ? Align(runInfo_.baseK / NUM_TWO, BASIC_BLOCK_SIZE_256) :
                                                        runInfo_.baseK;
    }
}

// Rebalance capacity bound for one MN side: the L0 K-tile budget, the L0C accumulator
// grid and the K-inner L1 budget with the scenario reserve taken off the top.
uint64_t WeightQuantSwatTilingSolver::GetMaxBaseWithLimit(bool isRightMatrix, uint64_t baseMNBufferLimit,
                                                          uint64_t baseAlignUnit, bool isMemoryBound,
                                                          uint64_t l1ReserveSize) const
{
    uint64_t shapeValue = isRightMatrix ? shape_.n : shape_.m;
    uint64_t kAlignValue = Align(shape_.k, BLOCK_CUBE_SIZE);
    // Cube bound keeps the L0 K tile at 128B to hide the fixpipe; memory bound does not.
    uint64_t kLimitValue = isMemoryBound ? BLOCK_CUBE_SIZE : BASIC_BLOCK_K_128_BYTE / DATA_SIZE_UINT8;
    uint64_t minKL0 = std::min(kLimitValue, kAlignValue) * DATA_SIZE_UINT8;
    uint64_t maxBaseMNWithBuffer = baseMNBufferLimit / DATA_SIZE_FP32 / BLOCK_CUBE_SIZE;
    uint64_t l0Size = isRightMatrix ? platform_.l0bSize : platform_.l0aSize;
    uint64_t maxBaseBlock = std::min(l0Size / DB_SIZE / minKL0, maxBaseMNWithBuffer);
    // K-inner L1 budget: the K chunk stays on the 256B (memory bound) / 512B grid.
    uint64_t l1Avail = platform_.l1Size > l1ReserveSize ? platform_.l1Size - l1ReserveSize : 0UL;
    uint64_t kAlignUnit = isMemoryBound ? BASIC_BLOCK_K_256_BYTE : BASIC_BLOCK_K_512_BYTE;
    uint64_t maxBaseMNWithKInner = l1Avail / (NUM_TWO * DB_SIZE * DATA_SIZE_UINT8 * std::min(kAlignUnit, kAlignValue));
    maxBaseBlock = std::min(maxBaseBlock, maxBaseMNWithKInner);
    maxBaseBlock = std::min(Align(shapeValue, baseAlignUnit), FloorAlign(maxBaseBlock, baseAlignUnit));
    if (shapeValue < baseAlignUnit) {
        maxBaseBlock = std::min(maxBaseBlock, Align(shapeValue, BLOCK_CUBE_SIZE));
    }
    return maxBaseBlock;
}

double WeightQuantSwatTilingSolver::GetBalanceRateWithTail(uint64_t usedCoreNum, uint64_t baseM, uint64_t baseN) const
{
    uint64_t totalRound = CeilDiv(shape_.m, baseM) * CeilDiv(shape_.n, baseN);
    uint64_t mainRound = CeilDiv(totalRound, usedCoreNum) - 1UL;
    uint64_t totalTailSplit = usedCoreNum / (totalRound - usedCoreNum * mainRound);
    if (shape_.m <= BLOCK_CUBE_SIZE) {
        baseM = shape_.m;
    }
    if (shape_.n <= BLOCK_CUBE_SIZE) {
        baseN = shape_.n;
    }
    if (mainRound == 0UL || baseM * baseN / totalTailSplit < MIN_TAIL_BLOCK_SIZE) {
        return (static_cast<double>(shape_.m) * shape_.n / usedCoreNum) / ((mainRound + 1UL) * baseM * baseN);
    }
    uint64_t tailSplitSqrt = static_cast<uint64_t>(std::sqrt(totalTailSplit));
    uint64_t offset = (totalTailSplit - tailSplitSqrt * tailSplitSqrt) / tailSplitSqrt + 1UL;
    double tailRound = 1.0 / static_cast<double>(tailSplitSqrt * (tailSplitSqrt + offset - 1UL));
    return (static_cast<double>(shape_.m) * shape_.n / usedCoreNum) / ((mainRound + tailRound) * baseM * baseN);
}

// Shared rebalance selection (see the header). Deviations from the matmul_v3 reference are
// all scenario-driven: batch-1 rate form, no FP32 skip branch (A is fp8), no bias table,
// L0C alone as the MN buffer limit (the SWAT kernel never K-splits), the scenario N grid,
// and baseK refined here (the SWAT K windows are solved later in CalcPathSpecificL1).
void WeightQuantSwatTilingSolver::RebalanceBasicBlock(uint64_t baseMStart, uint64_t l1ReserveSize)
{
    const double hbmBW = matmul_v4::HBM_BANDWIDTH_V100;
    const double l2BW = matmul_v4::L2_BANDWIDTH_V100;
    double computePower = static_cast<double>(CUBE_ELEM_FP8) * matmul_v4::FREQUENCY_v100 * 0.001 * platform_.aicNum;
    double cmr = (static_cast<double>(shape_.m) + shape_.n) / (static_cast<double>(shape_.m) * shape_.n);
    // No K split: the output tile never spans L0C and UB, so only L0C bounds the MN grid.
    uint64_t baseMNBufferLimit = platform_.l0cSize;
    double l2CacheUsage = std::max((static_cast<double>(shape_.m) + shape_.n) * shape_.k / L2_SIZE_V100, 1.0);
    double cubeBoundEdge = (l2BW / computePower) + l2CacheUsage * (1.0 - l2BW / hbmBW) * cmr -
                           (1.0 + l2BW / hbmBW) / shape_.k;

    uint64_t baseMAlignUnit = BLOCK_CUBE_SIZE;
    uint64_t baseNAlignUnit = GetBaseNAlign();
    uint64_t baseMBest = std::min(Align(shape_.m, BLOCK_CUBE_SIZE), baseMStart);
    uint64_t baseNBest = std::max(BLOCK_CUBE_SIZE,
                                  std::min(Align(shape_.n, BLOCK_CUBE_SIZE),
                                           FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32 / baseMBest, baseNAlignUnit)));
    double cubeBoundParamBest = 1.0 / baseMBest + 1.0 / baseNBest;
    bool isMemoryBound = cubeBoundParamBest > cubeBoundEdge;

    uint64_t maxBaseM = GetMaxBaseWithLimit(false, baseMNBufferLimit, baseMAlignUnit, isMemoryBound, l1ReserveSize);
    uint64_t maxBaseN = GetMaxBaseWithLimit(true, baseMNBufferLimit, baseNAlignUnit, isMemoryBound, l1ReserveSize);
    maxBaseM = std::min(maxBaseM, baseMStart);

    runInfo_.baseM = std::max(BLOCK_CUBE_SIZE, std::min(maxBaseM, baseMStart));
    runInfo_.baseN = std::max(
        BLOCK_CUBE_SIZE,
        std::min(maxBaseN, FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32 / runInfo_.baseM, baseNAlignUnit)));
    double cubeBoundParam = 1.0 / runInfo_.baseM + 1.0 / runInfo_.baseN;
    double cubeBoundEdgeScaled = cubeBoundEdge * CUBE_BOUND_RATIO;
    double balanceRate = GetBalanceRateWithTail(platform_.aicNum, runInfo_.baseM, runInfo_.baseN);

    for (uint64_t curBaseM = maxBaseM; curBaseM >= 1UL && curBaseM <= maxBaseM; curBaseM -= baseMAlignUnit) {
        uint64_t curMaxBaseN = std::min(maxBaseN,
                                        FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32 / curBaseM, baseNAlignUnit));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN >= 1UL && curBaseN <= curMaxBaseN; curBaseN -= baseNAlignUnit) {
            double curCubeBoundParam = 1.0 / curBaseM + 1.0 / curBaseN;
            double curBalanceRate = GetBalanceRateWithTail(platform_.aicNum, curBaseM, curBaseN);
            // Current best already balance-saturated: skip candidates that only add traffic.
            bool skipCond = balanceRate >= BALANCE_RATE_EDGE && curCubeBoundParam > cubeBoundParam &&
                            curCubeBoundParam > cubeBoundEdgeScaled && cubeBoundEdgeScaled > 0.0;
            if (skipCond) {
                continue;
            }
            // Cube-bound feasible with a better balance, or the best balance-per-traffic.
            bool cubeBoundCond = curCubeBoundParam <= cubeBoundEdgeScaled && curBalanceRate > balanceRate;
            bool balanceCond = ((curCubeBoundParam / curBalanceRate) < (cubeBoundParam / balanceRate)) ||
                               ((std::abs(curCubeBoundParam / curBalanceRate - cubeBoundParam / balanceRate) <
                                 REBALANCE_EPSILON) &&
                                curBalanceRate > balanceRate);
            if (cubeBoundCond || balanceCond) {
                if (cubeBoundCond) {
                    cubeBoundEdgeScaled = curCubeBoundParam;
                }
                runInfo_.baseM = curBaseM;
                runInfo_.baseN = curBaseN;
                cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
            }
        }
    }
    runInfo_.baseM = std::min(Align(shape_.m, BLOCK_CUBE_SIZE), runInfo_.baseM);
    runInfo_.baseN = std::min(Align(shape_.n, BLOCK_CUBE_SIZE), runInfo_.baseN);

    // K refinement (matmul_v3 GetBaseK): whole K preferred, else fill the L0 K budget on
    // the scenario grid.
    uint64_t kAlignValue = Align(shape_.k, GetBaseKAlign());
    uint64_t maxBaseK = platform_.l0aSize / DB_SIZE / DATA_SIZE_UINT8 / std::max(runInfo_.baseM, runInfo_.baseN);
    if (kAlignValue <= maxBaseK) {
        runInfo_.baseK = kAlignValue;
    } else if (maxBaseK >= BASIC_BLOCK_K_256_BYTE) {
        runInfo_.baseK = FloorAlign(maxBaseK, BASIC_BLOCK_K_256_BYTE);
    } else {
        runInfo_.baseK = std::min(BASIC_BLOCK_SIZE_128,
                                  std::max(GetBaseKAlign(), FloorAlign(maxBaseK, GetBaseKAlign())));
    }
}

// Derives the base tile counters from the shape and the solved base block; mirrors the
// device scheduler construction-time counting.
void WeightQuantSwatTilingSolver::CalcTailCounters()
{
    runInfo_.mBlockCnt = CeilDiv(shape_.m, runInfo_.baseM);
    runInfo_.nBlockCnt = CeilDiv(shape_.n, runInfo_.baseN);
    runInfo_.totalBlockCnt = runInfo_.mBlockCnt * runInfo_.nBlockCnt;
    runInfo_.tailBlockCnt = runInfo_.totalBlockCnt % platform_.aicNum;
    runInfo_.mTailSize = shape_.m - (runInfo_.mBlockCnt - 1UL) * runInfo_.baseM;
    runInfo_.nTailSize = shape_.n - (runInfo_.nBlockCnt - 1UL) * runInfo_.baseN;
}

// Tail merge: repack the trailing window rows at a smaller aligned pitch so near-empty
// tail rows waste less padded compute. The merge moves tail-row origins off the base
// pitch, so require the inner (K) axis to be cache-line aligned (fp8 A rows are k
// bytes). The N merge additionally requires runInfo_.baseN to be aligned to the configured
// granularity so the aligned pitch can never exceed runInfo_.baseN (NZ: 32, the fractal
// boundary).
void WeightQuantSwatTilingSolver::OptimizeEdgeBasicBlock()
{
    if (runInfo_.mBlockCnt == 1UL && runInfo_.nBlockCnt == 1UL) {
        return;
    }

    bool isInnerAxisAlign = (shape_.k * DATA_SIZE_UINT8) % MTE2_CACHELINE_SIZE == 0UL;
    uint64_t mTailSize = shape_.m % runInfo_.baseM;
    if (runInfo_.mBlockCnt > 1UL && mTailSize > 0UL && isInnerAxisAlign) {
        uint64_t baseTailCntMax = std::min((runInfo_.baseM - mTailSize) / BLOCK_CUBE_SIZE, runInfo_.mBlockCnt);
        uint64_t windowSize = std::min(TAIL_WINDOW_LEN, runInfo_.mBlockCnt);
        uint64_t mainWindowNum = runInfo_.mBlockCnt / windowSize - 1UL;
        uint64_t tailWindowSize = runInfo_.mBlockCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * runInfo_.baseM;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = Align(CeilDiv(mergeLen * runInfo_.baseM + mTailSize, mergeLen + 1UL),
                                         BLOCK_CUBE_SIZE);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * runInfo_.baseM + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                runInfo_.mTailMain = newTailMain;
                runInfo_.mBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }

    uint64_t nTailSize = shape_.n % runInfo_.baseN;
    bool nMergeAllowed = isInnerAxisAlign && (runInfo_.baseN % nMergeAlign_ == 0UL);
    if (runInfo_.nBlockCnt > 1UL && nTailSize > 0UL && nMergeAllowed) {
        uint64_t baseTailCntMax = std::min((runInfo_.baseN - nTailSize) / nMergeAlign_, runInfo_.nBlockCnt);
        uint64_t windowSize = std::min(TAIL_WINDOW_LEN, runInfo_.nBlockCnt);
        uint64_t mainWindowNum = runInfo_.nBlockCnt / windowSize - 1UL;
        uint64_t tailWindowSize = runInfo_.nBlockCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * runInfo_.baseN;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = Align(CeilDiv(mergeLen * runInfo_.baseN + nTailSize, mergeLen + 1UL), nMergeAlign_);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * runInfo_.baseN + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                runInfo_.nTailMain = newTailMain;
                runInfo_.nBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }
}

// Tail split: split the global tail tiles into runInfo_.mTailTile x runInfo_.nTailTile sub-tiles to
// keep idle cores busy, growing the split factors while the resulting tail tile count
// stays within platform_.aicNum. The N axis never splits when disallowed (NZ: split sub-tile
// origins are only 16-aligned, but NZ needs 32).
void WeightQuantSwatTilingSolver::CalcTailBasicBlock()
{
    if (runInfo_.tailBlockCnt == 0UL) {
        return;
    }

    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    uint64_t& preSplitValid = runInfo_.mTailSize >= runInfo_.nTailSize ? mTile : nTile;
    uint64_t& secSplitValid = runInfo_.mTailSize >= runInfo_.nTailSize ? nTile : mTile;
    uint64_t mTileMax = CeilDiv(runInfo_.baseM, BLOCK_CUBE_SIZE);
    uint64_t nTileMax = nSplitAllowed_ ? CeilDiv(runInfo_.baseN, BLOCK_CUBE_SIZE) : 1UL;
    uint64_t preSplitMax = runInfo_.mTailSize >= runInfo_.nTailSize ? mTileMax : nTileMax;
    uint64_t secSplitMax = runInfo_.mTailSize >= runInfo_.nTailSize ? nTileMax : mTileMax;
    bool splitMFirst = runInfo_.mTailSize >= runInfo_.nTailSize;
    bool updated = true;
    while (updated) {
        updated = false;
        uint64_t currentUsedCoreNum = CalUsedCoreNum(mTile, nTile);
        uint64_t preCandidateM = splitMFirst ? preSplit + 1UL : secSplit;
        uint64_t preCandidateN = splitMFirst ? secSplit : preSplit + 1UL;
        uint64_t preCandidateUsedCoreNum = CalUsedCoreNum(preCandidateM, preCandidateN);
        if (preSplit < preSplitMax && preCandidateUsedCoreNum <= platform_.aicNum &&
            preCandidateUsedCoreNum > currentUsedCoreNum) {
            preSplitValid = ++preSplit;
            updated = true;
            currentUsedCoreNum = preCandidateUsedCoreNum;
        }
        uint64_t secCandidateM = splitMFirst ? preSplit : secSplit + 1UL;
        uint64_t secCandidateN = splitMFirst ? secSplit + 1UL : preSplit;
        uint64_t secCandidateUsedCoreNum = CalUsedCoreNum(secCandidateM, secCandidateN);
        if (secSplit < secSplitMax && secCandidateUsedCoreNum <= platform_.aicNum &&
            secCandidateUsedCoreNum > currentUsedCoreNum) {
            secSplitValid = ++secSplit;
            updated = true;
        }
    }

    runInfo_.mTailTile = mTile;
    runInfo_.nTailTile = nTile;
}

// Launch core count: every AIC when the base tiles cover them, otherwise the
// split-aware tail tile total (the device scheduler's GetTileCount).
uint32_t WeightQuantSwatTilingSolver::CalcLaunchCoreNum() const
{
    if (runInfo_.totalBlockCnt >= platform_.aicNum) {
        return static_cast<uint32_t>(platform_.aicNum);
    }
    return static_cast<uint32_t>(CalUsedCoreNum(runInfo_.mTailTile, runInfo_.nTailTile));
}

bool WeightQuantSwatTilingSolver::CalcPathSpecificL1(std::string& reason)
{
    uint64_t maxStepK = std::min(STEPK_THRESHOLD, CeilDiv(shape_.k, runInfo_.baseK));
    for (uint64_t stepK = maxStepK; stepK > 0UL; --stepK) {
        uint64_t kBl1Size = std::min(shape_.k, stepK * runInfo_.baseK);
        uint64_t nBl1Size = std::min(shape_.n, runInfo_.baseN);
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

uint64_t WeightQuantSwatTilingSolver::CalcMaxScaleFactor(uint64_t stepK) const
{
    uint64_t kL1Size = stepK * runInfo_.baseK;
    return std::max<uint64_t>(1UL, std::min(SCALE_FACTOR_MAX, CeilDiv(shape_.k, kL1Size)));
}

bool WeightQuantSwatTilingSolver::ValidateTilingResult() const
{
    bool hasValidTileShape = runInfo_.baseM > 0UL && runInfo_.baseN > 0UL && runInfo_.baseK > 0UL &&
                             runInfo_.baseK % matmul_v4::K_ALIGN_SIZE_MX == 0UL && runInfo_.tileShapeKL1 > 0UL &&
                             runInfo_.tileShapeKL1 % runInfo_.baseK == 0UL && runInfo_.tileShapeScaleKL1 > 0UL &&
                             runInfo_.tileShapeScaleKL1 % runInfo_.tileShapeKL1 == 0UL;
    if (!hasValidTileShape) {
        return false;
    }
    uint64_t nBl1Size = std::min(shape_.n, runInfo_.baseN);
    uint64_t kBl1Size = std::min(shape_.k, runInfo_.tileShapeKL1);
    uint64_t expectedN = 0UL;
    uint64_t expectedK = 0UL;
    bool hasValidBub = FindBubSize(nBl1Size, kBl1Size, expectedN, expectedK);
    return IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK) &&
           IsL1Feasible(runInfo_.tileShapeKL1, runInfo_.tileShapeScaleKL1) && hasValidBub &&
           runInfo_.nBubSize == expectedN && runInfo_.kBubSize == expectedK;
}

bool WeightQuantSwatTilingSolver::IsL0Feasible(uint64_t baseM, uint64_t baseN, uint64_t baseK) const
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
    uint64_t aL1Size = runInfo_.baseM * kL1SizeAligned * DATA_SIZE_UINT8;
    uint64_t bL1Size = runInfo_.baseN * kL1SizeAligned * DATA_SIZE_UINT8;
    uint64_t scaleAL1Size = runInfo_.baseM * scaleKL1SizeAligned * DATA_SIZE_UINT8 / matmul_v4::MX_GROUP_SIZE;
    uint64_t scaleBL1Size = runInfo_.baseN * scaleKL1SizeAligned * DATA_SIZE_UINT8 / matmul_v4::MX_GROUP_SIZE;
    uint64_t biasL1Size = hasBias_ ? Align(runInfo_.baseN, BLOCK_CUBE_SIZE) * biasDataSize_ : 0UL;
    uint64_t buffersPerHalf = targetL1BufferNum_ / NUM_TWO;
    uint64_t halfL1Use = buffersPerHalf * (aL1Size + bL1Size + biasL1Size) + scaleAL1Size + scaleBL1Size;
    // Kernel buffer 1 starts at the fixed 256 KiB boundary, so the shorter physical half sets the limit.
    uint64_t halfL1Limit = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE);
    return halfL1Use <= halfL1Limit;
}

bool WeightQuantSwatTilingSolver::IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const
{
    return nBubSize > 0UL && kBubSize > 0UL && kBubSize % matmul_v4::K_ALIGN_SIZE_MX == 0UL &&
           GetBubSize(targetL1BufferNum_, nBubSize, kBubSize) <= platform_.ubSize;
}

void WeightQuantSwatTilingSolver::BuildTilingData(uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale,
                                                  bool weightNz, ge::DataType yDtype, SwatTilingData& tilingData) const
{
    tilingData = {};
    tilingData.m = static_cast<uint32_t>(shape_.m);
    tilingData.n = static_cast<uint32_t>(shape_.n);
    tilingData.k = static_cast<uint32_t>(shape_.k);
    tilingData.baseM = static_cast<uint32_t>(runInfo_.baseM);
    tilingData.baseN = static_cast<uint32_t>(runInfo_.baseN);
    tilingData.baseK = static_cast<uint32_t>(runInfo_.baseK);
    tilingData.tileShapeKL1 = static_cast<uint32_t>(runInfo_.tileShapeKL1);
    tilingData.tileShapeScaleKL1 = static_cast<uint32_t>(runInfo_.tileShapeScaleKL1);
    tilingData.usedCoreNum = CalcLaunchCoreNum();
    tilingData.cubeNumBlocksM = static_cast<uint32_t>(runInfo_.mBlockCnt);
    tilingData.cubeNumBlocksN = static_cast<uint32_t>(runInfo_.nBlockCnt);
    tilingData.iterateOrder = ORDER_N;
    tilingData.mTailTile = static_cast<uint32_t>(runInfo_.mTailTile);
    tilingData.nTailTile = static_cast<uint32_t>(runInfo_.nTailTile);
    tilingData.mBaseTailSplitCnt = static_cast<uint32_t>(runInfo_.mBaseTailSplitCnt);
    tilingData.nBaseTailSplitCnt = static_cast<uint32_t>(runInfo_.nBaseTailSplitCnt);
    tilingData.mTailMain = static_cast<uint32_t>(runInfo_.mTailMain);
    tilingData.nTailMain = static_cast<uint32_t>(runInfo_.nTailMain);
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
        uint64_t singleBiasBufferSize = Align(runInfo_.baseN, biasVectorElements) * biasDataSize_;
        sizeBias = NUM_TWO * bufferNum * singleBiasBufferSize;
    }
    return sizeWeightIn + sizeWeightOut + sizeBias;
}

uint64_t WeightQuantSwatTilingSolver::GetBiasDataSize(ge::DataType yDtype)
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

uint64_t WeightQuantSwatTilingSolver::CalUsedCoreNum(uint64_t mTile, uint64_t nTile) const
{
    uint64_t usedCoreNum = 0UL;
    uint64_t baseRoundTileNum = runInfo_.totalBlockCnt - runInfo_.tailBlockCnt;
    for (uint64_t tailIdx = 0UL; tailIdx < runInfo_.tailBlockCnt; ++tailIdx) {
        uint64_t mTileIdx = 0UL;
        uint64_t nTileIdx = 0UL;
        GetLogicalTileCoord(baseRoundTileNum + tailIdx, mTileIdx, nTileIdx);
        usedCoreNum += CalcValidSplitCount(GetSingleCoreM(mTileIdx), GetSingleCoreN(nTileIdx), mTile, nTile);
    }
    return usedCoreNum;
}

uint64_t WeightQuantSwatTilingSolver::CalcValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN, uint64_t mTile,
                                                          uint64_t nTile) const
{
    uint64_t singleCoreMSplit = Align(CeilDiv(singleCoreM, mTile), BLOCK_CUBE_SIZE);
    uint64_t singleCoreNSplit = Align(CeilDiv(singleCoreN, nTile), BLOCK_CUBE_SIZE);
    uint64_t validM = std::min(mTile, CeilDiv(singleCoreM, singleCoreMSplit));
    uint64_t validN = std::min(nTile, CeilDiv(singleCoreN, singleCoreNSplit));
    return validM * validN;
}

void WeightQuantSwatTilingSolver::GetLogicalTileCoord(uint64_t tileIdx, uint64_t& mTileIdx, uint64_t& nTileIdx) const
{
    uint64_t mCoreNum = std::min(TAIL_WINDOW_LEN, runInfo_.mBlockCnt);
    uint64_t mainRow = runInfo_.mBlockCnt / mCoreNum - 1UL;
    uint64_t mTailCoreNum = runInfo_.mBlockCnt - mCoreNum * mainRow;
    uint64_t rowIdx = tileIdx / (mCoreNum * runInfo_.nBlockCnt);
    if (rowIdx < mainRow) {
        uint64_t localTileIdx = tileIdx - rowIdx * mCoreNum * runInfo_.nBlockCnt;
        mTileIdx = rowIdx * mCoreNum + localTileIdx % mCoreNum;
        nTileIdx = (localTileIdx / mCoreNum) % runInfo_.nBlockCnt;
    } else {
        rowIdx = mainRow;
        uint64_t tailIdx = tileIdx - mainRow * mCoreNum * runInfo_.nBlockCnt;
        mTileIdx = mainRow * mCoreNum + tailIdx % mTailCoreNum;
        nTileIdx = (tailIdx / mTailCoreNum) % runInfo_.nBlockCnt;
    }
    if ((rowIdx & 1UL) != 0UL) {
        nTileIdx = runInfo_.nBlockCnt - 1UL - nTileIdx;
    }
}

uint64_t WeightQuantSwatTilingSolver::GetSingleCoreM(uint64_t mTileIdx) const
{
    uint64_t mBaseNormCnt = runInfo_.mBlockCnt - runInfo_.mBaseTailSplitCnt;
    if (mTileIdx >= mBaseNormCnt) {
        uint64_t mMergeSize = shape_.m - mBaseNormCnt * runInfo_.baseM;
        uint64_t mBaseTailMain = runInfo_.mBaseTailSplitCnt == 1UL ? mMergeSize : runInfo_.mTailMain;
        uint64_t mBaseTailLast = mMergeSize - (runInfo_.mBaseTailSplitCnt - 1UL) * mBaseTailMain;
        return mTileIdx < runInfo_.mBlockCnt - 1UL ? mBaseTailMain : mBaseTailLast;
    }
    return runInfo_.baseM;
}

uint64_t WeightQuantSwatTilingSolver::GetSingleCoreN(uint64_t nTileIdx) const
{
    uint64_t nBaseNormCnt = runInfo_.nBlockCnt - runInfo_.nBaseTailSplitCnt;
    if (nTileIdx >= nBaseNormCnt) {
        uint64_t nMergeSize = shape_.n - nBaseNormCnt * runInfo_.baseN;
        uint64_t nBaseTailMain = runInfo_.nBaseTailSplitCnt == 1UL ? nMergeSize : runInfo_.nTailMain;
        uint64_t nBaseTailLast = nMergeSize - (runInfo_.nBaseTailSplitCnt - 1UL) * nBaseTailMain;
        return nTileIdx < runInfo_.nBlockCnt - 1UL ? nBaseTailMain : nBaseTailLast;
    }
    return runInfo_.baseN;
}

// ---------------------------------------------------------------------------
// Per-group A8W4 (T-CG) scenario solver
// ---------------------------------------------------------------------------

WeightQuantPergroupSwatTilingSolver::WeightQuantPergroupSwatTilingSolver(uint64_t targetL1BufferNum,
                                                                         bool allowConservativeFallback)
    : WeightQuantSwatTilingSolver(targetL1BufferNum, allowConservativeFallback)
{}

// NZ tail knobs: 32-aligned merge pitch, no N splits (fractal boundary). weightNz_ is
// assigned by Solve before this call. The base block comes from the shared rebalance with
// the TCG knobs: the 240 M start, and the trailing yScale row (baseN * sizeof(uint64_t),
// the kernel InitL1Storage layout) reserved off the L1 budget.
bool WeightQuantPergroupSwatTilingSolver::CalcBasicBlock(std::string& reason)
{
    nMergeAlign_ = weightNz_ ? static_cast<uint64_t>(matmul_v4::NZ_C0_SIZE) : BLOCK_CUBE_SIZE;
    nSplitAllowed_ = !weightNz_;
    uint64_t yScaleReserve = Align(std::min(shape_.n, BASIC_BLOCK_SIZE_256), GetBaseNAlign()) * sizeof(uint64_t);
    RebalanceBasicBlock(BASE_M_START_PERGROUP, yScaleReserve);
    return FinalizeBasicBlock(reason);
}

uint64_t WeightQuantPergroupSwatTilingSolver::GetBaseKAlign() const { return matmul_v4::K_ALIGN_SIZE; }

// NZ needs the 32-aligned tile N (fractal boundary).
uint64_t WeightQuantPergroupSwatTilingSolver::GetBaseNAlign() const
{
    return weightNz_ ? static_cast<uint64_t>(matmul_v4::NZ_C0_SIZE) : BLOCK_CUBE_SIZE;
}

// Keep the K refinement within k: the L0 tile must not pad past the matrix tail.
uint64_t WeightQuantPergroupSwatTilingSolver::GetAdjustKGranularity() const { return matmul_v4::K_ALIGN_SIZE; }

// Kernel InitL1Storage mirror: A/B slots per buffer mode plus the trailing yScale row.
bool WeightQuantPergroupSwatTilingSolver::IsL1Feasible(uint64_t tileShapeKL1, uint64_t tileShapeScaleKL1) const
{
    if (platform_.l1Size == 0UL) {
        return false;
    }
    const uint64_t aL1Bytes = runInfo_.baseM * tileShapeScaleKL1; // kAL1, fp8
    const uint64_t bL1Bytes = runInfo_.baseN * tileShapeKL1;      // kBL1, fp8
    const uint64_t yScaleBytes = runInfo_.baseN * sizeof(uint64_t);
    if (targetL1BufferNum_ == 1UL) {
        return aL1Bytes + bL1Bytes + yScaleBytes <= platform_.l1Size;
    }
    if (targetL1BufferNum_ == L1_FOUR_BUFFER) {
        return NUM_TWO * (aL1Bytes + bL1Bytes) + yScaleBytes <= platform_.l1Size / NUM_TWO;
    }
    return NUM_TWO * (aL1Bytes + bL1Bytes) + yScaleBytes <= platform_.l1Size;
}

// Kernel InitUbStorage mirror: weight in/out plus the per-group scale and VF mask
// (replaces the MX bias region).
uint64_t WeightQuantPergroupSwatTilingSolver::GetBubSize(uint64_t bufferNum, uint64_t nBubSize, uint64_t kDimSize) const
{
    const uint64_t pipelineNum = bufferNum == L1_FOUR_BUFFER ? L1_FOUR_BUFFER : (weightNz_ ? 1UL : NUM_TWO);
    uint64_t sizeWeightIn = 0UL;
    uint64_t sizeWeightOut = 0UL;
    uint64_t sizeScale = 0UL;
    if (weightNz_) {
        sizeWeightIn = pipelineNum * nBubSize * kDimSize / INT4_PACK_NUM;
        sizeWeightOut = pipelineNum * nBubSize * kDimSize;
        sizeScale = pipelineNum * CeilDiv(kDimSize, groupSize_) * nBubSize * SCALE_TYPE_BYTES;
    } else {
        sizeWeightIn = pipelineNum * nBubSize * Align(kDimSize, UB_IN_ALIGN_64) / INT4_PACK_NUM;
        sizeWeightOut = pipelineNum * (Align(nBubSize, BLOCK_CUBE_SIZE) + 1UL) * Align(kDimSize, ONE_BLK_SIZE_ELE);
        sizeScale = pipelineNum * nBubSize * Align(CeilDiv(kDimSize, groupSize_), ONE_BLK_SIZE_ELE) * SCALE_TYPE_BYTES;
    }
    return sizeWeightIn + sizeWeightOut + sizeScale + SCALE_MASK_BYTES;
}

// QUAD: one bub per AIV (half the BL1 buffer on one axis). Non-QUAD: BySize search.
bool WeightQuantPergroupSwatTilingSolver::FindBubSize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize,
                                                      uint64_t& kBubSize) const
{
    if (weightNz_ && nBl1Size % NZ_SLOT_ALIGN_64 != 0UL && kBl1Size % NZ_SLOT_ALIGN_64 != 0UL) {
        return false;
    }
    if (targetL1BufferNum_ != L1_FOUR_BUFFER) {
        FindBubSizeBySize(nBl1Size, kBl1Size, nBubSize, kBubSize);
        return IsBubTilingValid(nBubSize, kBubSize);
    }

    const uint64_t alignSize = weightNz_ ? static_cast<uint64_t>(matmul_v4::NZ_C0_SIZE) : BLOCK_CUBE_SIZE;
    if (nBl1Size > alignSize) {
        nBubSize = Align(CeilDiv(nBl1Size, NUM_TWO), alignSize);
        kBubSize = kBl1Size;
    } else if (weightNz_) {
        // NZ must not halve K: it drives the never-verified kernel K-split path
        // (CopyVecOut2L1NzKSplit). Reject and fall through to the conservative stage.
        return false;
    } else {
        nBubSize = nBl1Size;
        kBubSize = CeilDiv(kBl1Size / groupSize_, NUM_TWO) * groupSize_;
    }
    return IsBubTilingValid(nBubSize, kBubSize);
}

void WeightQuantPergroupSwatTilingSolver::FindBubSizeBySize(uint64_t nBl1Size, uint64_t kBl1Size, uint64_t& nBubSize,
                                                            uint64_t& kBubSize) const
{
    const uint64_t minLoad = static_cast<uint64_t>(matmul_v4::MTE2_MIN_LOAD_SIZE_V100);
    const uint64_t cacheLine = static_cast<uint64_t>(matmul_v4::CACHE_LINE_V100);
    // NZ bub N stays on the 32-grid even for a ragged slot N; the kernel clamps
    // each bub's work to the valid N.
    const uint64_t slotN = weightNz_ ? Align(nBl1Size, static_cast<uint64_t>(matmul_v4::NZ_C0_SIZE)) : nBl1Size;
    if (nBl1Size * kBl1Size <= minLoad && GetBubSize(targetL1BufferNum_, slotN, kBl1Size) <= platform_.ubSize) {
        nBubSize = slotN;
        kBubSize = kBl1Size;
        return;
    }

    kBubSize = kBl1Size;
    nBubSize = Align(CeilDiv(minLoad, kBubSize), BLOCK_CUBE_SIZE);
    nBubSize = std::min(nBubSize, nBl1Size);
    nBubSize = std::max(BLOCK_CUBE_SIZE, nBubSize);
    if (GetBubSize(targetL1BufferNum_, nBubSize, kBubSize) > platform_.ubSize) {
        nBubSize = BLOCK_CUBE_SIZE;
        kBubSize = std::min(minLoad / BLOCK_CUBE_SIZE, kBl1Size);
    }

    if (kBl1Size % cacheLine > 0UL) {
        return;
    }
    for (uint64_t tmpKBub = kBl1Size; tmpKBub >= cacheLine; tmpKBub -= cacheLine) {
        for (uint64_t tmpNBub = BLOCK_CUBE_SIZE; tmpNBub <= nBl1Size; tmpNBub += BLOCK_CUBE_SIZE) {
            if (GetBubSize(targetL1BufferNum_, tmpNBub, tmpKBub) > platform_.ubSize || tmpNBub * tmpKBub < minLoad) {
                continue;
            }
            // Ideal: both axes divide exactly, no ragged last block.
            if (kBl1Size % tmpKBub == 0UL && nBl1Size % tmpNBub == 0UL) {
                nBubSize = tmpNBub;
                kBubSize = tmpKBub;
                return;
            }
        }
    }
}

bool WeightQuantPergroupSwatTilingSolver::CalcConservativeTiling(std::string& reason)
{
    runInfo_ = {};
    runInfo_.baseM = BLOCK_CUBE_SIZE;
    runInfo_.baseN = weightNz_ ? static_cast<uint64_t>(matmul_v4::NZ_C0_SIZE) : BLOCK_CUBE_SIZE;
    runInfo_.baseK = std::min(shape_.k, K_ALIGN_SIZE_MX_L1);
    // NZ conservative runs the single-buffer mode (whole-slot serial bub, AIV0 only):
    // the only verified bub shape for BL1 == 1.
    targetL1BufferNum_ = weightNz_ ? 1UL : targetL1BufferNum_;
    if (!IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK)) {
        reason = "minimum per-group base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    CalcTailCounters();
    CalcTailBasicBlock();
    if (!CalcPathSpecificL1(reason) || !ValidateTilingResult()) {
        reason = "minimum per-group base shape cannot satisfy L1/UB capacity";
        return false;
    }
    return true;
}
} // namespace optiling

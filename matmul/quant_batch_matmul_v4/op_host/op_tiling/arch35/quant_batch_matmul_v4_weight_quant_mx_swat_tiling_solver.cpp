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
 * \file quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp
 * \brief Input validation, SWAT layout/capacity rules and kernel tiling serialization.
 */

#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_common.h"

#include <algorithm>
#include <array>
#include <limits>

#include "quant_batch_matmul_v4_tiling.h"
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_helper.h"

namespace {
using namespace optiling::weight_quant_mx_swat;
constexpr uint64_t STEPK_THRESHOLD = 4UL;
constexpr uint64_t BASEM_BASEN_RATIO = 2UL;
constexpr uint64_t MTE2_CACHELINE_SIZE = 128UL;
constexpr uint64_t SCALE_FACTOR_MAX = 4UL;
constexpr uint64_t DATA_SIZE_UINT8 = 1UL;
constexpr uint64_t VECTOR_REG_BYTES = 256UL;
constexpr uint32_t ORDER_N = 1U;
// Leave one quarter of the remaining L2 capacity outside the M1 weight
// prefix. This is cache headroom, not a hardware associativity assumption.
constexpr uint64_t M1_L2_HEADROOM_DIVISOR = 4UL;
constexpr uint64_t L1_OPERAND_ALIGNMENT = 512UL;

} // namespace

namespace optiling {
using SwatTilingData = qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData;

WeightQuantMxSwatTilingSolver::WeightQuantMxSwatTilingSolver(uint64_t targetL1BufferNum, bool allowConservativeFallback,
                                                               uint64_t targetUbBufferNum)
    : configuredL1BufferNum_(targetL1BufferNum), l1BufferNum_(targetL1BufferNum),
      configuredUbBufferNum_(targetUbBufferNum), allowConservativeFallback_(allowConservativeFallback)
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
    WeightQuantMxSwatTilingHelper helper(*this);
    if (!helper.SelectTiling(reason)) {
        return false;
    }
    BuildTilingData(groupSize, hasBias, hasX1Scale, hasX2Scale, weightNz, yDtype, tilingData);
    return true;
}

void WeightQuantMxSwatTilingSolver::RebuildBasicBlock(uint64_t baseM, uint64_t baseN, uint64_t baseK)
{
    // Edge-merge and tail-split fields belong to this geometry, not the previous candidate.
    runInfo_ = {};
    runInfo_.baseM = baseM;
    runInfo_.baseN = baseN;
    runInfo_.baseK = baseK;
    runInfo_.mBlockCnt = CeilDiv(shape_.m, baseM);
    runInfo_.nBlockCnt = CeilDiv(shape_.n, baseN);
    runInfo_.totalBlockCnt = runInfo_.mBlockCnt * runInfo_.nBlockCnt;
    runInfo_.tailBlockCnt = runInfo_.totalBlockCnt % platform_.aicNum;
    runInfo_.mTailSize = shape_.m - (runInfo_.mBlockCnt - 1UL) * baseM;
    runInfo_.nTailSize = shape_.n - (runInfo_.nBlockCnt - 1UL) * baseN;
    OptimizeEdgeBasicBlock();
    CalcTailBasicBlock();
}

bool WeightQuantMxSwatTilingSolver::CalcConservativeTiling(std::string& reason)
{
    runInfo_ = {};
    runInfo_.baseM = BLOCK_CUBE_SIZE;
    runInfo_.baseN = BLOCK_CUBE_SIZE;
    runInfo_.baseK = K_ALIGN_SIZE_MX_L1;
    if (!IsL0Feasible(runInfo_.baseM, runInfo_.baseN, runInfo_.baseK)) {
        reason = "minimum SWAT base shape exceeds L0A/L0B/L0C capacity";
        return false;
    }

    runInfo_.mBlockCnt = CeilDiv(shape_.m, runInfo_.baseM);
    runInfo_.nBlockCnt = CeilDiv(shape_.n, runInfo_.baseN);
    runInfo_.totalBlockCnt = runInfo_.mBlockCnt * runInfo_.nBlockCnt;
    runInfo_.tailBlockCnt = runInfo_.totalBlockCnt % platform_.aicNum;
    runInfo_.mTailSize = shape_.m - (runInfo_.mBlockCnt - 1UL) * runInfo_.baseM;
    runInfo_.nTailSize = shape_.n - (runInfo_.nBlockCnt - 1UL) * runInfo_.baseN;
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
    l1BufferNum_ = configuredL1BufferNum_ == 0UL ? DB_SIZE : configuredL1BufferNum_;
    ubBufferNum_ = configuredUbBufferNum_ == 0UL ? l1BufferNum_ : configuredUbBufferNum_;
    if (configuredUbBufferNum_ != 0UL && configuredUbBufferNum_ != DB_SIZE && configuredUbBufferNum_ != L1_FOUR_BUFFER) {
        reason = "target UB buffer count must be automatic (0), 2 or 4";
        return false;
    }
    if (configuredL1BufferNum_ != 0UL && configuredL1BufferNum_ != DB_SIZE && configuredL1BufferNum_ != L1_FOUR_BUFFER) {
        reason = "target L1 buffer count must be automatic (0), 2 or 4";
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

void WeightQuantMxSwatTilingSolver::AdjustBasicBlock()
{
    uint64_t mMaxTile = CeilDiv(shape_.m, BLOCK_CUBE_SIZE);
    uint64_t nMaxTile = CeilDiv(shape_.n, BLOCK_CUBE_SIZE);
    uint64_t tempBaseM = runInfo_.baseM;
    uint64_t tempBaseN = runInfo_.baseN;

    uint64_t mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, runInfo_.baseM));
    uint64_t nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, runInfo_.baseN));
    if (mMaxTile > nMaxTile) {
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
        mCnt = std::max<uint64_t>(1UL, platform_.aicNum / nCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
    } else {
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, platform_.aicNum / mCnt);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
    }

    mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
    nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    while (tempBaseN > tempBaseM * BASEM_BASEN_RATIO && nCnt < platform_.aicNum / NUM_TWO &&
           tempBaseN != BLOCK_CUBE_SIZE) {
        nCnt *= NUM_TWO;
        mCnt = std::max<uint64_t>(1UL, platform_.aicNum / nCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    }
    while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO && mCnt < platform_.aicNum / NUM_TWO &&
           tempBaseM != BLOCK_CUBE_SIZE) {
        mCnt *= NUM_TWO;
        nCnt = std::max<uint64_t>(1UL, platform_.aicNum / mCnt);
        tempBaseM = Align(CeilDiv(shape_.m, mCnt), BLOCK_CUBE_SIZE);
        tempBaseN = Align(CeilDiv(shape_.n, nCnt), BLOCK_CUBE_SIZE);
        mCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.m, tempBaseM));
        nCnt = std::max<uint64_t>(1UL, CeilDiv(shape_.n, tempBaseN));
    }

    uint64_t kAlignValue = Align(shape_.k, BASIC_BLOCK_SIZE_128);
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

void WeightQuantMxSwatTilingSolver::OptimizeEdgeBasicBlock()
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
    if (runInfo_.nBlockCnt > 1UL && nTailSize > 0UL && isInnerAxisAlign) {
        uint64_t baseTailCntMax = std::min((runInfo_.baseN - nTailSize) / BLOCK_CUBE_SIZE, runInfo_.nBlockCnt);
        uint64_t windowSize = std::min(TAIL_WINDOW_LEN, runInfo_.nBlockCnt);
        uint64_t mainWindowNum = runInfo_.nBlockCnt / windowSize - 1UL;
        uint64_t tailWindowSize = runInfo_.nBlockCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * runInfo_.baseN;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            uint64_t newTailMain = Align(CeilDiv(mergeLen * runInfo_.baseN + nTailSize, mergeLen + 1UL),
                                         BLOCK_CUBE_SIZE);
            uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * runInfo_.baseN + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                runInfo_.nTailMain = newTailMain;
                runInfo_.nBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }
}

void WeightQuantMxSwatTilingSolver::CalcTailBasicBlock()
{
    if (runInfo_.tailBlockCnt == 0UL) {
        return;
    }

    struct TailShape {
        uint64_t m = 0UL;
        uint64_t n = 0UL;
        uint64_t count = 0UL;
    };
    // Each axis has at most normal, merged-main and final-tail lengths.
    std::array<TailShape, 9UL> tailShapes{};
    uint64_t shapeCount = 0UL;
    const uint64_t firstTail = runInfo_.totalBlockCnt - runInfo_.tailBlockCnt;
    for (uint64_t idx = firstTail; idx < runInfo_.totalBlockCnt; ++idx) {
        uint64_t mi = 0UL;
        uint64_t ni = 0UL;
        GetLogicalTileCoord(idx, mi, ni);
        const uint64_t m = GetSingleCoreM(mi);
        const uint64_t n = GetSingleCoreN(ni);
        uint64_t entry = 0UL;
        while (entry < shapeCount && (tailShapes[entry].m != m || tailShapes[entry].n != n)) {
            ++entry;
        }
        if (entry == shapeCount) {
            tailShapes[shapeCount++] = {m, n, 0UL};
        }
        ++tailShapes[entry].count;
    }
    auto usedCores = [&](uint64_t splitM, uint64_t splitN) {
        uint64_t used = 0UL;
        for (uint64_t idx = 0UL; idx < shapeCount; ++idx) {
            const auto& tail = tailShapes[idx];
            used += tail.count * CalcValidSplitCount(tail.m, tail.n, splitM, splitN);
        }
        return used;
    };

    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    uint64_t& preSplitValid = runInfo_.mTailSize >= runInfo_.nTailSize ? mTile : nTile;
    uint64_t& secSplitValid = runInfo_.mTailSize >= runInfo_.nTailSize ? nTile : mTile;
    uint64_t mTileMax = CeilDiv(runInfo_.baseM, BLOCK_CUBE_SIZE);
    uint64_t nTileMax = CeilDiv(runInfo_.baseN, BLOCK_CUBE_SIZE);
    uint64_t preSplitMax = runInfo_.mTailSize >= runInfo_.nTailSize ? mTileMax : nTileMax;
    uint64_t secSplitMax = runInfo_.mTailSize >= runInfo_.nTailSize ? nTileMax : mTileMax;
    bool splitMFirst = runInfo_.mTailSize >= runInfo_.nTailSize;
    bool updated = true;
    while (updated) {
        updated = false;
        uint64_t currentUsedCoreNum = usedCores(mTile, nTile);
        uint64_t preCandidateM = splitMFirst ? preSplit + 1UL : secSplit;
        uint64_t preCandidateN = splitMFirst ? secSplit : preSplit + 1UL;
        uint64_t preCandidateUsedCoreNum = usedCores(preCandidateM, preCandidateN);
        if (preSplit < preSplitMax && preCandidateUsedCoreNum <= platform_.aicNum &&
            preCandidateUsedCoreNum > currentUsedCoreNum) {
            preSplitValid = ++preSplit;
            updated = true;
            currentUsedCoreNum = preCandidateUsedCoreNum;
        }
        uint64_t secCandidateM = splitMFirst ? preSplit : secSplit + 1UL;
        uint64_t secCandidateN = splitMFirst ? secSplit + 1UL : preSplit;
        uint64_t secCandidateUsedCoreNum = usedCores(secCandidateM, secCandidateN);
        if (secSplit < secSplitMax && secCandidateUsedCoreNum <= platform_.aicNum &&
            secCandidateUsedCoreNum > currentUsedCoreNum) {
            secSplitValid = ++secSplit;
            updated = true;
        }
    }

    runInfo_.mTailTile = mTile;
    runInfo_.nTailTile = nTile;
}

bool WeightQuantMxSwatTilingSolver::CalcPathSpecificL1(std::string& reason)
{
    const uint64_t maxStepK = std::min(STEPK_THRESHOLD, CeilDiv(shape_.k, runInfo_.baseK));
    RunInfo selected = runInfo_;
    uint64_t bestCommands = std::numeric_limits<uint64_t>::max();
    for (uint64_t stepK = maxStepK; stepK > 0UL; --stepK) {
        const uint64_t kl = stepK * runInfo_.baseK;
        uint64_t nUb = 0UL, kUb = 0UL;
        if (!FindBubSize(std::min(shape_.n, runInfo_.baseN), std::min(shape_.k, kl), nUb, kUb)) {
            continue;
        }
        const uint64_t factor = CalcMaxScaleFactor(stepK);
        if (factor == 0UL || !IsL1Feasible(kl, kl * factor)) {
            continue;
        }
        // Count A data and A/B scale GM-to-L1 commands. This ranks staging
        // choices for large M without fitting a device-time coefficient.
        const uint64_t commands = CeilDiv(shape_.k, kl) + NUM_TWO * CeilDiv(shape_.k, kl * factor);
        if (commands < bestCommands) {
            selected.tileShapeKL1 = kl;
            selected.tileShapeScaleKL1 = kl * factor;
            selected.nBubSize = nUb;
            selected.kBubSize = kUb;
            bestCommands = commands;
        }
        if (!weightNz_ || hasBias_ || runInfo_.baseM < runInfo_.baseN) {
            break;
        }
    }
    if (bestCommands == std::numeric_limits<uint64_t>::max()) {
        reason = "cannot satisfy L1 and path-specific UB capacity constraints";
        return false;
    }
    runInfo_ = selected;
    return true;
}

uint64_t WeightQuantMxSwatTilingSolver::CalcMaxScaleFactor(uint64_t stepK) const
{
    const uint64_t kL1Size = stepK * runInfo_.baseK;
    if (platform_.l1Size <= L1_HALF_SIZE || kL1Size == 0UL) {
        return 0UL;
    }
    const uint64_t halfLimit = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE);
    const uint64_t mn = runInfo_.baseM + runInfo_.baseN;
    const uint64_t biasBytes = hasBias_ ? Align(Align(runInfo_.baseN, BLOCK_CUBE_SIZE) * biasDataSize_,
                                                 L1_OPERAND_ALIGNMENT) : 0UL;
    const uint64_t dataBytes = (l1BufferNum_ / NUM_TWO) *
                               (mn * Align(kL1Size, K_ALIGN_SIZE_MX_L1) + biasBytes);
    if (dataBytes >= halfLimit || mn == 0UL) {
        return 0UL;
    }
    // Scale remains double-buffered: one scale A/B pair per fixed L1 half.
    const uint64_t scaleKCapacity = FloorAlign((halfLimit - dataBytes) * matmul_v4::MX_GROUP_SIZE / mn,
                                              K_ALIGN_SIZE_MX_L1);
    const uint64_t capacityFactor = std::min(CeilDiv(shape_.k, kL1Size), scaleKCapacity / kL1Size);
    return weightNz_ ? capacityFactor : std::min(SCALE_FACTOR_MAX, capacityFactor);
}

bool WeightQuantMxSwatTilingSolver::ValidateTilingResult() const
{
    bool hasValidTileShape = runInfo_.baseM > 0UL && runInfo_.baseN > 0UL && runInfo_.baseK > 0UL &&
                             runInfo_.baseK % K_ALIGN_SIZE_MX_L1 == 0UL && runInfo_.tileShapeKL1 > 0UL &&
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

bool WeightQuantMxSwatTilingSolver::IsL0Feasible(uint64_t baseM, uint64_t baseN, uint64_t baseK) const
{
    // Capacity includes the K64 padding performed by the device, including
    // the final short K fragment, and both ping-pong operand slots.
    const uint64_t physicalK = Align(baseK, K_ALIGN_SIZE_MX_L1);
    uint64_t a2Size = baseM * physicalK * DB_SIZE;
    uint64_t b2Size = baseN * physicalK * DB_SIZE;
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
    uint64_t biasL1Size = hasBias_ ? Align(Align(runInfo_.baseN, BLOCK_CUBE_SIZE) * biasDataSize_,
                                                 L1_OPERAND_ALIGNMENT) : 0UL;
    uint64_t buffersPerHalf = l1BufferNum_ / NUM_TWO;
    uint64_t halfL1Use = buffersPerHalf * (aL1Size + bL1Size + biasL1Size) + scaleAL1Size + scaleBL1Size;
    // Kernel buffer 1 starts at the fixed 256 KiB boundary, so the shorter physical half sets the limit.
    uint64_t halfL1Limit = std::min(L1_HALF_SIZE, platform_.l1Size - L1_HALF_SIZE);
    return halfL1Use <= halfL1Limit;
}

bool WeightQuantMxSwatTilingSolver::IsBubTilingValid(uint64_t nBubSize, uint64_t kBubSize) const
{
    return nBubSize > 0UL && kBubSize > 0UL && kBubSize % matmul_v4::K_ALIGN_SIZE_MX == 0UL &&
           GetBubSize(ubBufferNum_, nBubSize, kBubSize) <= platform_.ubSize;
}

void WeightQuantMxSwatTilingSolver::BuildTilingData(uint64_t groupSize, bool hasBias, bool hasX1Scale, bool hasX2Scale,
                                                    bool weightNz, ge::DataType yDtype,
                                                    SwatTilingData& tilingData) const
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
    tilingData.usedCoreNum = static_cast<uint32_t>(runInfo_.totalBlockCnt >= platform_.aicNum ?
                                                       platform_.aicNum :
                                                       CalUsedCoreNum(runInfo_.mTailTile, runInfo_.nTailTile));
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
    tilingData.l1BufferNum = static_cast<uint32_t>(l1BufferNum_);
    tilingData.ubBufferNum = static_cast<uint32_t>(ubBufferNum_);

    tilingData.weightCachePolicy = GetWeightCachePolicy(runInfo_);
}

uint32_t WeightQuantMxSwatTilingSolver::GetWeightCachePolicy(const RunInfo& info) const
{
    const bool singleMTile = info.mBlockCnt == 1UL && info.mTailTile == 1UL;
    if (weightNz_ && singleMTile && platform_.l2Size != 0UL) {
        const uint64_t packedWeightBytes =
            (Align(shape_.k, K_ALIGN_SIZE_MX_BLOCK) / INT4_PACK_NUM) * Align(shape_.n, BLOCK_CUBE_SIZE);
        const uint64_t scaleBBytes =
            (Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE) * shape_.n * DATA_SIZE_UINT8;
        const uint64_t weightWorkingSetBytes = packedWeightBytes + scaleBBytes;
        if (weightWorkingSetBytes > platform_.l2Size) {
            // Subtraction avoids overflowing 2 * l2Size.
            if (weightWorkingSetBytes - platform_.l2Size > platform_.l2Size) {
                return 1U;
            } else {
                uint64_t cacheBudget = platform_.l2Size / NUM_TWO;
                if (shape_.m == 1UL) {
                    // A single row has no M-direction weight reuse. Account
                    // for its complete A/scale/output working set before
                    // assigning the remaining L2 space to a reusable W4 prefix.
                    // The former half-L2 limit needlessly streamed more B in
                    // this path. Keep headroom for competing cache lines;
                    // fully resident and multi-row paths retain their policy.
                    // biasDataSize_ is initialized from yDtype even without bias.
                    const uint64_t otherBytes = scaleBBytes + shape_.k +
                        Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE +
                        shape_.n * biasDataSize_ * (hasBias_ ? NUM_TWO : 1UL);
                    if (otherBytes < platform_.l2Size) {
                        const uint64_t available = platform_.l2Size - otherBytes;
                        cacheBudget = available - CeilDiv(available, M1_L2_HEADROOM_DIVISOR);
                    }
                }
                // Keep complete KL1 stages cacheable. A half-stage boundary
                // can favor just one AIV, while AIC readiness waits for both.
                const uint64_t packedBytesPerK = Align(shape_.n, BLOCK_CUBE_SIZE) / INT4_PACK_NUM;
                const uint64_t cachedK = FloorAlign(cacheBudget / packedBytesPerK,
                                                    info.tileShapeKL1);
                if (info.tileShapeKL1 % K_ALIGN_SIZE_MX_BLOCK == 0UL &&
                    cachedK != 0UL && cachedK < shape_.k) {
                    return static_cast<uint32_t>(cachedK);
                }
                // Retain normal caching if a complete K32-aligned KL1 cannot fit.
            }
        }
    }
    return 0U;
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
    if (l1BufferNum_ == L1_FOUR_BUFFER && nBl1Size > BLOCK_CUBE_SIZE) {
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

uint64_t WeightQuantMxSwatTilingSolver::CalUsedCoreNum(uint64_t mTile, uint64_t nTile) const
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

uint64_t WeightQuantMxSwatTilingSolver::CalcValidSplitCount(uint64_t singleCoreM, uint64_t singleCoreN,
                                                            uint64_t mTile, uint64_t nTile) const
{
    // ceil(ceil(d / t) / 16) == ceil(ceil(d / 16) / t).
    // Compute in cube blocks, and avoid division for an unsplit or saturated axis.
    auto valid = [](uint64_t dim, uint64_t tiles) {
        const uint64_t blocks = CeilDiv(dim, BLOCK_CUBE_SIZE);
        if (blocks == 0UL || tiles == 0UL) {
            return 0UL;
        }
        if (tiles == 1UL) {
            return 1UL;
        }
        if (tiles >= blocks) {
            return blocks;
        }
        if (blocks <= std::numeric_limits<uint32_t>::max()) {
            const uint32_t b = static_cast<uint32_t>(blocks);
            const uint32_t t = static_cast<uint32_t>(tiles);
            const uint32_t perTile = (b - 1U) / t + 1U;
            return static_cast<uint64_t>((b - 1U) / perTile + 1U);
        }
        return CeilDiv(blocks, CeilDiv(blocks, tiles));
    };
    return valid(singleCoreM, mTile) * valid(singleCoreN, nTile);
}

void WeightQuantMxSwatTilingSolver::GetLogicalTileCoord(uint64_t tileIdx, uint64_t& mTileIdx,
                                                        uint64_t& nTileIdx) const
{
    // Callers enumerate valid logical tiles. A single M window is forward
    // ordered and needs no window-number or redundant modulo-N division.
    if (runInfo_.mBlockCnt == 1UL) {
        mTileIdx = 0UL;
        nTileIdx = tileIdx;
        return;
    }
    if (runInfo_.mBlockCnt <= TAIL_WINDOW_LEN) {
        mTileIdx = tileIdx % runInfo_.mBlockCnt;
        nTileIdx = tileIdx / runInfo_.mBlockCnt;
        return;
    }
    const uint64_t mainRow = runInfo_.mBlockCnt / TAIL_WINDOW_LEN - 1UL;
    const uint64_t mainTiles = mainRow * TAIL_WINDOW_LEN * runInfo_.nBlockCnt;
    uint64_t rowIdx = mainRow;
    if (tileIdx < mainTiles) {
        const uint64_t windowTiles = TAIL_WINDOW_LEN * runInfo_.nBlockCnt;
        rowIdx = tileIdx / windowTiles;
        const uint64_t local = tileIdx - rowIdx * windowTiles;
        mTileIdx = rowIdx * TAIL_WINDOW_LEN + local % TAIL_WINDOW_LEN;
        nTileIdx = local / TAIL_WINDOW_LEN;
    } else {
        const uint64_t rows = runInfo_.mBlockCnt - mainRow * TAIL_WINDOW_LEN;
        const uint64_t local = tileIdx - mainTiles;
        mTileIdx = mainRow * TAIL_WINDOW_LEN + local % rows;
        nTileIdx = local / rows;
    }
    if ((rowIdx & 1UL) != 0UL) {
        nTileIdx = runInfo_.nBlockCnt - 1UL - nTileIdx;
    }
}

uint64_t WeightQuantMxSwatTilingSolver::GetSingleCoreM(uint64_t mTileIdx) const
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

uint64_t WeightQuantMxSwatTilingSolver::GetSingleCoreN(uint64_t nTileIdx) const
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
} // namespace optiling

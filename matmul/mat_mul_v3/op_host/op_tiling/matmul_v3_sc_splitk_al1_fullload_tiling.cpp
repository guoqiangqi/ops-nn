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
 * \file matmul_v3_sc_splitk_al1_fullload_tiling.cpp
 * \brief Single-core split-K + A L1 full load tiling helpers (tilingKey 65569).
 *        Not to be confused with the generic AL1 full load template (DoAL1FullLoadTiling).
 */

#include "matmul_v3_sc_splitk_al1_fullload_tiling.h"

#include "log/log.h"
#include "matmul/common/op_host/math_util.h"

using Ops::NN::MathUtil;

namespace optiling {
namespace matmul_v3 {
namespace {

constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_L1_RPC_RESERVE = 256UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_BASE_K_ALIGN = BASIC_ALIGN_32;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K = SC_SPLITK_AL1_FULLLOAD_BASE_K_ALIGN;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_MAX_BASE_K = BASIC_BLOCK_SIZE_256;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_L1_ADJUST_MAX = 3UL;
constexpr uint64_t SC_SPLITK_BTRANS_KSTRIP_ALIGN_512B = 512UL;
constexpr uint64_t SC_SPLITK_BTRANS_KSTRIP_ALIGN_256B = 256UL;

constexpr uint64_t kNdInnerAxisBaseNCandidates[] = {
    BASIC_ALIGN_512, 384UL, BASIC_BLOCK_SIZE_256, 192UL, BASIC_BLOCK_SIZE_128,
    96UL, BASIC_BLOCK_SIZE_64, 32UL,
};
constexpr size_t kNdInnerAxisBaseNCandidateCnt = sizeof(kNdInnerAxisBaseNCandidates) / sizeof(uint64_t);

struct NStripSplitInfo {
    uint64_t nCnt = 0;
    uint64_t usedCoreNum = 0;
    uint64_t headCoreNum = 0;
    uint64_t tailCoreNum = 0;
};

bool IsL0BlockFitWithDb(uint64_t blockBytes, uint64_t l0Size)
{
    return blockBytes > 0 && blockBytes * DB_SIZE <= l0Size;
}

bool IsL0CubeBlockFit(uint64_t baseM, uint64_t baseN, uint64_t baseK, uint64_t l0ASize, uint64_t l0BSize,
    uint64_t aDtypeSize, uint64_t bDtypeSize)
{
    return IsL0BlockFitWithDb(baseM * baseK * aDtypeSize, l0ASize) &&
        IsL0BlockFitWithDb(baseN * baseK * bDtypeSize, l0BSize);
}

uint64_t CalcMaxBaseKForL0Db(uint64_t l0ASize, uint64_t l0BSize, uint64_t baseM, uint64_t baseN,
    uint64_t aDtypeSize, uint64_t bDtypeSize)
{
    if (baseM == 0 || baseN == 0) {
        return 0;
    }
    uint64_t maxKa = ops::FloorDiv(l0ASize, DB_SIZE * aDtypeSize * baseM);
    uint64_t maxKb = ops::FloorDiv(l0BSize, DB_SIZE * bDtypeSize * baseN);
    return ops::FloorAlign(std::min(maxKa, maxKb), SC_SPLITK_AL1_FULLLOAD_BASE_K_ALIGN);
}

uint64_t CapStepKaByK(uint64_t stepKa, uint64_t kValue, uint64_t baseK)
{
    if (baseK == 0UL) {
        return 0UL;
    }
    uint64_t maxStepKa = kValue / baseK;
    stepKa = std::min(stepKa, maxStepKa);
    return stepKa >= 1UL ? stepKa : 0UL;
}

uint64_t CalcMaxBaseNForL0C(uint64_t l0CSize, uint64_t baseM, uint64_t dbL0c)
{
    if (baseM == 0 || dbL0c == 0) {
        return 0;
    }
    return ops::FloorDiv(l0CSize, baseM * dbL0c * DATA_SIZE_FP32);
}

bool IsL0CFit(uint64_t baseM, uint64_t baseN, uint64_t l0CSize, uint64_t dbL0c)
{
    return baseM > 0 && baseN > 0 && dbL0c > 0 &&
        baseM * baseN * dbL0c * DATA_SIZE_FP32 <= l0CSize;
}

NStripSplitInfo CalcNStripSplitInfo(uint64_t nValue, uint64_t baseN, uint64_t aicNum)
{
    NStripSplitInfo info;
    if (baseN == 0UL || aicNum == 0UL) {
        return info;
    }
    info.nCnt = MathUtil::CeilDivision(nValue, baseN);
    info.usedCoreNum = std::min(info.nCnt, aicNum);
    uint64_t preCoreNum = info.nCnt % info.usedCoreNum;
    if (preCoreNum == 0UL) {
        preCoreNum = info.usedCoreNum;
    }
    info.headCoreNum = preCoreNum;
    info.tailCoreNum = info.usedCoreNum - preCoreNum;
    return info;
}

uint64_t CapBaseKByPolicy(uint64_t maxBaseK)
{
    if (maxBaseK > SC_SPLITK_AL1_FULLLOAD_MAX_BASE_K) {
        return SC_SPLITK_AL1_FULLLOAD_MAX_BASE_K;
    }
    return maxBaseK;
}

bool IsBetterCubeCmRatio(uint64_t baseM, uint64_t baseN, uint64_t baseK, uint64_t bestBaseM,
    uint64_t bestBaseN, uint64_t bestBaseK)
{
    if (baseK == 0UL || bestBaseK == 0UL) {
        return baseK > bestBaseK;
    }
    uint64_t curNum = baseM * baseN;
    uint64_t curDen = baseK * (baseM + baseN);
    uint64_t bestNum = bestBaseM * bestBaseN;
    uint64_t bestDen = bestBaseK * (bestBaseM + bestBaseN);
    return curNum * bestDen > bestNum * curDen;
}

uint64_t CalcALK1LoopNum(uint64_t singleCoreK, uint64_t stepKa, uint64_t baseK)
{
    if (singleCoreK == 0UL || stepKa == 0UL || baseK == 0UL) {
        return UINT64_MAX;
    }
    return MathUtil::CeilDivision(singleCoreK, stepKa * baseK);
}

uint64_t EstimateALK1LoopNum(uint64_t singleCoreK, uint64_t baseM, uint64_t baseN, uint64_t baseK,
    uint64_t stepM, uint64_t totalL1Size, bool hasBias, uint64_t aDtypeSize, uint64_t bDtypeSize)
{
    if (baseK == 0UL || stepM == 0UL || singleCoreK == 0UL) {
        return UINT64_MAX;
    }
    uint64_t biasL1Size = hasBias ? baseN * DATA_SIZE_FP32 : 0UL;
    if (totalL1Size <= biasL1Size) {
        return UINT64_MAX;
    }
    uint64_t availableL1 = totalL1Size - biasL1Size;
    uint64_t baseBlockA = baseM * baseK * aDtypeSize;
    uint64_t baseBlockB = baseN * baseK * bDtypeSize;
    uint64_t minBL1 = DB_SIZE * baseBlockB;
    if (minBL1 >= availableL1 || baseBlockA == 0UL) {
        return UINT64_MAX;
    }
    uint64_t remain = availableL1 - minBL1;
    uint64_t maxStepKa = remain / (stepM * baseBlockA);
    maxStepKa = CapStepKaByK(maxStepKa, singleCoreK, baseK);
    if (maxStepKa < 1UL) {
        return UINT64_MAX;
    }
    return CalcALK1LoopNum(singleCoreK, maxStepKa, baseK);
}

uint64_t CalcPolicyBaseK(const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM, uint64_t baseN,
    uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c)
{
    if (!IsL0CFit(baseM, baseN, compile.l0CSize, dbL0c)) {
        return 0UL;
    }
    uint64_t maxBaseK = CapBaseKByPolicy(CalcMaxBaseKForL0Db(compile.l0ASize, compile.l0BSize, baseM, baseN,
        aDtypeSize, bDtypeSize));
    if (maxBaseK < SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K) {
        return 0UL;
    }
    if (!IsL0CubeBlockFit(baseM, baseN, maxBaseK, compile.l0ASize, compile.l0BSize, aDtypeSize, bDtypeSize)) {
        for (uint64_t tryBaseK = maxBaseK - SC_SPLITK_AL1_FULLLOAD_BASE_K_ALIGN;
            tryBaseK >= SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K;
            tryBaseK -= SC_SPLITK_AL1_FULLLOAD_BASE_K_ALIGN) {
            if (IsL0CubeBlockFit(baseM, baseN, tryBaseK, compile.l0ASize, compile.l0BSize,
                    aDtypeSize, bDtypeSize)) {
                return tryBaseK;
            }
            if (tryBaseK == SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K) {
                break;
            }
        }
        return 0UL;
    }
    return maxBaseK;
}

bool TryFitBaseBlock(const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM, uint64_t tryBaseN,
    uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c)
{
    if (tryBaseN > CalcMaxBaseNForL0C(compile.l0CSize, baseM, dbL0c)) {
        return false;
    }
    if (!IsL0CFit(baseM, tryBaseN, compile.l0CSize, dbL0c)) {
        return false;
    }
    uint64_t policyBaseK = CalcPolicyBaseK(compile, baseM, tryBaseN, aDtypeSize, bDtypeSize, dbL0c);
    return policyBaseK >= SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K;
}

uint64_t SelectOptimalBaseK(const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM, uint64_t baseN,
    uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c)
{
    return CalcPolicyBaseK(compile, baseM, baseN, aDtypeSize, bDtypeSize, dbL0c);
}

bool IsNStripLoadBalanced(const NStripSplitInfo &splitInfo)
{
    if (splitInfo.usedCoreNum == 0UL) {
        return false;
    }
    return splitInfo.tailCoreNum == 0UL || splitInfo.headCoreNum >= splitInfo.tailCoreNum;
}

bool TrySelectBaseBlockWithBaseN(const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM,
    uint64_t nValue, uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c, uint64_t tryBaseN,
    uint64_t &outBaseN)
{
    if (!TryFitBaseBlock(compile, baseM, tryBaseN, aDtypeSize, bDtypeSize, dbL0c)) {
        return false;
    }
    outBaseN = tryBaseN;
    return true;
}

bool IsPerfectNStripSplit(const NStripSplitInfo &splitInfo)
{
    return splitInfo.nCnt == splitInfo.usedCoreNum;
}

struct L1StepCandidate {
    uint64_t stepKa = 0;
    uint64_t stepKb = 0;
    uint64_t stepN = 0;
    uint64_t depthA1 = 0;
    uint64_t depthB1 = 0;
    uint64_t bL1 = 0;
    uint64_t aL1 = 0;
};

uint64_t CalcBKStripByteSize(uint64_t stepKb, uint64_t baseK, uint64_t bDtypeSize)
{
    return stepKb * baseK * bDtypeSize;
}

uint64_t CalcBKStripAlignScore(uint64_t kStripBytes)
{
    if (kStripBytes == 0UL) {
        return 0UL;
    }
    if (kStripBytes % SC_SPLITK_BTRANS_KSTRIP_ALIGN_512B == 0UL) {
        return 2UL;
    }
    if (kStripBytes % SC_SPLITK_BTRANS_KSTRIP_ALIGN_256B == 0UL) {
        return 1UL;
    }
    return 0UL;
}

bool TryEvaluateL1StepConfig(uint64_t availableL1, uint64_t biasL1Size, uint64_t stepM, uint64_t kValue,
    uint64_t singleCoreN, uint64_t baseN, uint64_t baseK, uint64_t tryStepN, uint64_t tryStepKb,
    uint64_t baseBlockA, uint64_t baseBlockB, L1StepCandidate &candidate);

bool IsBetterL1StepCandidate(const L1StepCandidate &current, const L1StepCandidate &best, uint64_t singleCoreK,
    uint64_t baseK, bool isBTrans, uint64_t bDtypeSize)
{
    if (best.stepKa == 0UL) {
        return true;
    }
    if (isBTrans) {
        uint64_t curAlign = CalcBKStripAlignScore(CalcBKStripByteSize(current.stepKb, baseK, bDtypeSize));
        uint64_t bestAlign = CalcBKStripAlignScore(CalcBKStripByteSize(best.stepKb, baseK, bDtypeSize));
        if (curAlign != bestAlign) {
            return curAlign > bestAlign;
        }
    }
    uint64_t curLoops = CalcALK1LoopNum(singleCoreK, current.stepKa, baseK);
    uint64_t bestLoops = CalcALK1LoopNum(singleCoreK, best.stepKa, baseK);
    if (curLoops != bestLoops) {
        return curLoops < bestLoops;
    }
    if (current.bL1 > best.bL1) {
        return true;
    }
    if (current.bL1 == best.bL1 && current.stepKa > best.stepKa) {
        return true;
    }
    return false;
}

bool SelectBestL1StepCandidate(bool isBTrans, uint64_t availableL1, uint64_t biasL1Size, uint64_t stepM,
    uint64_t kValue, uint64_t singleCoreN, uint64_t baseM, uint64_t baseN, uint64_t baseK, uint64_t aDtypeSize,
    uint64_t bDtypeSize, L1StepCandidate &best)
{
    best = L1StepCandidate{};
    if (baseN == 0UL || baseK == 0UL || baseM == 0UL) {
        return false;
    }
    uint64_t baseBlockA = baseM * baseK * aDtypeSize;
    uint64_t baseBlockB = baseN * baseK * bDtypeSize;
    if (baseBlockA == 0UL || baseBlockB == 0UL) {
        return false;
    }
    uint64_t maxStepN = MathUtil::CeilDivision(singleCoreN, baseN);
    if (maxStepN < 1UL) {
        maxStepN = 1UL;
    }

    for (uint64_t tryStepN = 1UL; tryStepN <= maxStepN; ++tryStepN) {
        if (tryStepN * baseN > singleCoreN) {
            continue;
        }
        uint64_t bUnit = tryStepN * DB_SIZE * baseBlockB;
        if (bUnit == 0UL) {
            continue;
        }
        uint64_t stepKbMax = (availableL1 > biasL1Size) ? (availableL1 - biasL1Size) / bUnit : 0UL;
        uint64_t kStepMax = kValue / baseK;
        if (kStepMax >= 1UL) {
            stepKbMax = std::min(stepKbMax, kStepMax);
        }
        if (stepKbMax < 1UL) {
            continue;
        }

        L1StepCandidate bestForStepN;
        L1StepCandidate current;
        for (uint64_t tryStepKb = 1UL; tryStepKb <= stepKbMax; ++tryStepKb) {
            if (!TryEvaluateL1StepConfig(availableL1, biasL1Size, stepM, kValue, singleCoreN, baseN, baseK,
                    tryStepN, tryStepKb, baseBlockA, baseBlockB, current)) {
                continue;
            }
            if (IsBetterL1StepCandidate(current, bestForStepN, kValue, baseK, isBTrans, bDtypeSize)) {
                bestForStepN = current;
            }
        }

        if (bestForStepN.stepKa >= 1UL) {
            best = bestForStepN;
            return true;
        }
    }
    return false;
}

bool IsBetterBaseNCandidate(uint64_t tryBaseN, uint64_t tryBaseK, const NStripSplitInfo &splitInfo, uint64_t baseM,
    uint64_t bestBaseN, uint64_t bestBaseK, const NStripSplitInfo &bestSplitInfo, uint64_t singleCoreK,
    uint64_t stepM, uint64_t totalL1Size, bool hasBias, uint64_t aDtypeSize, uint64_t bDtypeSize)
{
    if (bestBaseN == 0UL) {
        return true;
    }
    const bool curPerfect = IsPerfectNStripSplit(splitInfo);
    const bool bestPerfect = IsPerfectNStripSplit(bestSplitInfo);
    if (curPerfect != bestPerfect) {
        return curPerfect;
    }
    if (splitInfo.usedCoreNum != bestSplitInfo.usedCoreNum) {
        return splitInfo.usedCoreNum > bestSplitInfo.usedCoreNum;
    }
    if (!curPerfect) {
        uint64_t curSpread = splitInfo.headCoreNum - splitInfo.tailCoreNum;
        uint64_t bestSpread = bestSplitInfo.headCoreNum - bestSplitInfo.tailCoreNum;
        if (curSpread != bestSpread) {
            return curSpread < bestSpread;
        }
    }
    if (tryBaseN != bestBaseN) {
        return tryBaseN > bestBaseN;
    }
    uint64_t curLoops = EstimateALK1LoopNum(singleCoreK, baseM, tryBaseN, tryBaseK, stepM, totalL1Size, hasBias,
        aDtypeSize, bDtypeSize);
    uint64_t bestLoops = EstimateALK1LoopNum(singleCoreK, baseM, bestBaseN, bestBaseK, stepM, totalL1Size, hasBias,
        aDtypeSize, bDtypeSize);
    if (curLoops != bestLoops) {
        return curLoops < bestLoops;
    }
    return IsBetterCubeCmRatio(baseM, tryBaseN, tryBaseK, baseM, bestBaseN, bestBaseK);
}

bool IsBetterBTransBaseNCandidate(uint64_t tryBaseN, uint64_t tryBaseK, uint64_t curBKAlignScore,
    const NStripSplitInfo &splitInfo, uint64_t baseM, uint64_t bestBaseN, uint64_t bestBaseK,
    uint64_t bestBKAlignScore, const NStripSplitInfo &bestSplitInfo, uint64_t singleCoreK, uint64_t stepM,
    uint64_t totalL1Size, bool hasBias, uint64_t aDtypeSize, uint64_t bDtypeSize)
{
    if (bestBaseN == 0UL) {
        return true;
    }
    const bool curPerfect = IsPerfectNStripSplit(splitInfo);
    const bool bestPerfect = IsPerfectNStripSplit(bestSplitInfo);
    if (curPerfect != bestPerfect) {
        return curPerfect;
    }
    if (splitInfo.usedCoreNum != bestSplitInfo.usedCoreNum) {
        return splitInfo.usedCoreNum > bestSplitInfo.usedCoreNum;
    }
    if (!curPerfect) {
        uint64_t curSpread = splitInfo.headCoreNum - splitInfo.tailCoreNum;
        uint64_t bestSpread = bestSplitInfo.headCoreNum - bestSplitInfo.tailCoreNum;
        if (curSpread != bestSpread) {
            return curSpread < bestSpread;
        }
    }
    if (curBKAlignScore != bestBKAlignScore) {
        return curBKAlignScore > bestBKAlignScore;
    }
    if (tryBaseN != bestBaseN) {
        return tryBaseN > bestBaseN;
    }
    if (tryBaseK != bestBaseK) {
        return tryBaseK > bestBaseK;
    }
    uint64_t curLoops = EstimateALK1LoopNum(singleCoreK, baseM, tryBaseN, tryBaseK, stepM, totalL1Size, hasBias,
        aDtypeSize, bDtypeSize);
    uint64_t bestLoops = EstimateALK1LoopNum(singleCoreK, baseM, bestBaseN, bestBaseK, stepM, totalL1Size, hasBias,
        aDtypeSize, bDtypeSize);
    if (curLoops != bestLoops) {
        return curLoops < bestLoops;
    }
    return IsBetterCubeCmRatio(baseM, tryBaseN, tryBaseK, baseM, bestBaseN, bestBaseK);
}

bool SelectBaseBlockFromCandidates(const char *opName, const char *pathLabel, bool isBTrans,
    const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM, uint64_t nValue, uint64_t singleCoreK,
    uint64_t stepM, uint64_t totalL1Size, bool hasBias, uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c,
    uint64_t &outBaseN, uint64_t &outBaseK, bool &promotedLarge)
{
    promotedLarge = false;
    outBaseK = 0UL;
    uint64_t maxBaseNByL0C = CalcMaxBaseNForL0C(compile.l0CSize, baseM, dbL0c);

    uint64_t bestBaseN = 0UL;
    uint64_t bestBaseK = 0UL;
    uint64_t bestBKAlignScore = 0UL;
    NStripSplitInfo bestSplitInfo;
    for (size_t i = 0; i < kNdInnerAxisBaseNCandidateCnt; ++i) {
        uint64_t tryBaseN = kNdInnerAxisBaseNCandidates[i];
        if (tryBaseN > maxBaseNByL0C) {
            continue;
        }
        NStripSplitInfo splitInfo = CalcNStripSplitInfo(nValue, tryBaseN, compile.aicNum);
        if (!IsNStripLoadBalanced(splitInfo)) {
            continue;
        }
        uint64_t policyBaseK = CalcPolicyBaseK(compile, baseM, tryBaseN, aDtypeSize, bDtypeSize, dbL0c);
        if (policyBaseK < SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K) {
            continue;
        }
        uint64_t tryBaseKStart = policyBaseK;
        uint64_t tryBaseKEnd = SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K;
        if (!isBTrans) {
            tryBaseKStart = policyBaseK;
            tryBaseKEnd = policyBaseK;
        }
        for (uint64_t tryBaseK = tryBaseKStart; tryBaseK >= tryBaseKEnd;
            tryBaseK -= SC_SPLITK_AL1_FULLLOAD_BASE_K_ALIGN) {
            if (!IsL0CubeBlockFit(baseM, tryBaseN, tryBaseK, compile.l0ASize, compile.l0BSize, aDtypeSize,
                    bDtypeSize)) {
                if (tryBaseK == tryBaseKEnd) {
                    break;
                }
                continue;
            }
            uint64_t curBKAlignScore = 0UL;
            if (isBTrans) {
                uint64_t biasL1Size = hasBias ? tryBaseN * DATA_SIZE_FP32 : 0UL;
                if (totalL1Size <= biasL1Size) {
                    continue;
                }
                uint64_t availableL1 = totalL1Size - biasL1Size;
                uint64_t singleCoreN = tryBaseN * MathUtil::CeilDivision(splitInfo.nCnt, splitInfo.usedCoreNum);
                L1StepCandidate estL1;
                if (!SelectBestL1StepCandidate(true, availableL1, biasL1Size, stepM, singleCoreK, singleCoreN,
                        baseM, tryBaseN, tryBaseK, aDtypeSize, bDtypeSize, estL1)) {
                    continue;
                }
                curBKAlignScore = CalcBKStripAlignScore(
                    CalcBKStripByteSize(estL1.stepKb, tryBaseK, bDtypeSize));
            }
            bool isBetter = false;
            if (isBTrans) {
                isBetter = IsBetterBTransBaseNCandidate(tryBaseN, tryBaseK, curBKAlignScore, splitInfo, baseM,
                    bestBaseN, bestBaseK, bestBKAlignScore, bestSplitInfo, singleCoreK, stepM, totalL1Size, hasBias,
                    aDtypeSize, bDtypeSize);
            } else {
                isBetter = IsBetterBaseNCandidate(tryBaseN, tryBaseK, splitInfo, baseM, bestBaseN, bestBaseK,
                    bestSplitInfo, singleCoreK, stepM, totalL1Size, hasBias, aDtypeSize, bDtypeSize);
            }
            if (isBetter) {
                bestBaseN = tryBaseN;
                bestBaseK = tryBaseK;
                bestBKAlignScore = curBKAlignScore;
                bestSplitInfo = splitInfo;
            }
            if (!isBTrans) {
                break;
            }
            if (tryBaseK == tryBaseKEnd) {
                break;
            }
        }
    }

    if (bestBaseN != 0UL) {
        outBaseN = bestBaseN;
        outBaseK = bestBaseK;
        promotedLarge = (outBaseN >= 384UL);
        OP_LOGI(opName,
            "ScSplitKAl1FullLoad %s baseN=%lu baseK=%lu bKAlign=%lu nCnt=%lu usedCore=%lu head=%lu tail=%lu "
            "perfect=%d",
            pathLabel, outBaseN, outBaseK, bestBKAlignScore, bestSplitInfo.nCnt, bestSplitInfo.usedCoreNum,
            bestSplitInfo.headCoreNum, bestSplitInfo.tailCoreNum,
            static_cast<int>(IsPerfectNStripSplit(bestSplitInfo)));
        return true;
    }

    for (size_t i = 0; i < kNdInnerAxisBaseNCandidateCnt; ++i) {
        uint64_t tryBaseN = kNdInnerAxisBaseNCandidates[i];
        if (tryBaseN > maxBaseNByL0C) {
            continue;
        }
        if (TrySelectBaseBlockWithBaseN(compile, baseM, nValue, aDtypeSize, bDtypeSize, dbL0c, tryBaseN,
                outBaseN)) {
            outBaseK = CalcPolicyBaseK(compile, baseM, outBaseN, aDtypeSize, bDtypeSize, dbL0c);
            OP_LOGI(opName, "ScSplitKAl1FullLoad %s fallback baseN=%lu baseK=%lu", pathLabel, outBaseN, outBaseK);
            return true;
        }
    }
    return false;
}

bool SelectBaseBlockBTrans(const char *opName, const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM,
    uint64_t nValue, uint64_t singleCoreK, uint64_t stepM, uint64_t totalL1Size, bool hasBias,
    uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c, uint64_t &outBaseN, uint64_t &outBaseK,
    bool &promotedLarge)
{
    if (!SelectBaseBlockFromCandidates(opName, "bTrans", true, compile, baseM, nValue, singleCoreK, stepM,
            totalL1Size, hasBias, aDtypeSize, bDtypeSize, dbL0c, outBaseN, outBaseK, promotedLarge)) {
        return false;
    }
    promotedLarge = false;
    return true;
}

bool SelectBaseBlockBNd(const char *opName, const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM,
    uint64_t nValue, uint64_t singleCoreK, uint64_t stepM, uint64_t totalL1Size, bool hasBias,
    uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c, uint64_t &outBaseN, uint64_t &outBaseK,
    bool &promotedLarge)
{
    return SelectBaseBlockFromCandidates(opName, "nd inner-axis", false, compile, baseM, nValue, singleCoreK,
        stepM, totalL1Size, hasBias, aDtypeSize, bDtypeSize, dbL0c, outBaseN, outBaseK, promotedLarge);
}

bool SelectBaseBlock(const char *opName, const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM,
    uint64_t nValue, uint64_t singleCoreK, uint64_t stepM, uint64_t totalL1Size, bool hasBias, bool isBTrans,
    ge::DataType aType, uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c, uint64_t &outBaseN,
    uint64_t &outBaseK, bool &promotedLarge)
{
    (void)aType;
    if (isBTrans) {
        if (SelectBaseBlockBTrans(opName, compile, baseM, nValue, singleCoreK, stepM, totalL1Size, hasBias,
                aDtypeSize, bDtypeSize, dbL0c, outBaseN, outBaseK, promotedLarge)) {
            return true;
        }
    } else if (SelectBaseBlockBNd(opName, compile, baseM, nValue, singleCoreK, stepM, totalL1Size, hasBias,
            aDtypeSize, bDtypeSize, dbL0c, outBaseN, outBaseK, promotedLarge)) {
        return true;
    }
    OP_LOGI(opName, "ScSplitKAl1FullLoad SelectBaseBlock failed, baseM=%lu isBTrans=%d maxBaseNByL0C=%lu",
        baseM, static_cast<int>(isBTrans), CalcMaxBaseNForL0C(compile.l0CSize, baseM, dbL0c));
    return false;
}

uint64_t AlignStepKaDown(uint64_t stepKa, uint64_t stepKb)
{
    if (stepKb == 0UL) {
        return 0UL;
    }
    return (stepKa / stepKb) * stepKb;
}

bool TryEvaluateL1StepConfig(uint64_t availableL1, uint64_t biasL1Size, uint64_t stepM, uint64_t kValue,
    uint64_t singleCoreN, uint64_t baseN, uint64_t baseK, uint64_t tryStepN, uint64_t tryStepKb,
    uint64_t baseBlockA, uint64_t baseBlockB, L1StepCandidate &candidate)
{
    if (tryStepN < 1UL || tryStepKb < 1UL || stepM == 0UL || baseN == 0UL || baseBlockA == 0UL ||
        baseBlockB == 0UL) {
        return false;
    }
    if (tryStepN * baseN > singleCoreN) {
        return false;
    }
    uint64_t bL1 = tryStepN * tryStepKb * DB_SIZE * baseBlockB;
    if (bL1 + biasL1Size > availableL1) {
        return false;
    }
    uint64_t remain = availableL1 - bL1 - biasL1Size;
    uint64_t maxStepKa = remain / (stepM * baseBlockA);
    maxStepKa = CapStepKaByK(maxStepKa, kValue, baseK);
    uint64_t stepKa = AlignStepKaDown(maxStepKa, tryStepKb);
    if (stepKa < tryStepKb) {
        return false;
    }

    candidate.stepKa = stepKa;
    candidate.stepKb = tryStepKb;
    candidate.stepN = tryStepN;
    candidate.depthA1 = stepM * stepKa;
    candidate.depthB1 = tryStepN * tryStepKb * DB_SIZE;
    candidate.bL1 = bL1;
    candidate.aL1 = candidate.depthA1 * baseBlockA;
    return true;
}

bool SelectL1Steps(const char *opName, bool isBTrans, uint64_t availableL1, uint64_t biasL1Size, uint64_t stepM,
    uint64_t kValue, uint64_t singleCoreN, uint64_t baseM, uint64_t baseN, uint64_t aDtypeSize,
    uint64_t bDtypeSize, uint64_t baseK, uint64_t &stepKa, uint64_t &stepKb, uint64_t &stepN,
    uint64_t &depthA1, uint64_t &depthB1)
{
    if (baseN == 0UL || baseK == 0UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad SelectL1Steps failed: invalid baseN/baseK");
        return false;
    }
    L1StepCandidate best;
    if (!SelectBestL1StepCandidate(isBTrans, availableL1, biasL1Size, stepM, kValue, singleCoreN, baseM, baseN,
            baseK, aDtypeSize, bDtypeSize, best)) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad SelectL1Steps failed");
        return false;
    }
    stepKa = best.stepKa;
    stepKb = best.stepKb;
    stepN = best.stepN;
    depthA1 = best.depthA1;
    depthB1 = best.depthB1;
    OP_LOGI(opName,
        "ScSplitKAl1FullLoad SelectL1Steps: stepKa=%lu stepKb=%lu stepN=%lu depthA1=%lu depthB1=%lu "
        "aL1=%lu bL1=%lu bKStripBytes=%lu",
        stepKa, stepKb, stepN, depthA1, depthB1, best.aL1, best.bL1,
        CalcBKStripByteSize(stepKb, baseK, bDtypeSize));
    return true;
}

bool AdjustL1Overflow(const char *opName, uint64_t totalL1Size, MatmulV3RunInfo &runInfo,
    uint64_t stepM, uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t biasL1Size,
    uint64_t &stepKa, uint64_t &stepN, uint64_t &stepKb, uint64_t &depthA1, uint64_t &depthB1)
{
    uint64_t actualAL1Size = runInfo.baseM * runInfo.baseK * depthA1 * aDtypeSize;
    uint64_t actualBL1Size = runInfo.baseN * runInfo.baseK * depthB1 * bDtypeSize;
    uint64_t totalActualL1Size = actualAL1Size + actualBL1Size + biasL1Size;
    if (totalActualL1Size <= totalL1Size) {
        return true;
    }

    OP_LOGI(opName, "ScSplitKAl1FullLoad L1 overflow, adjust stepKa/stepN");
    uint64_t adjustCnt = 0;
    while (adjustCnt < SC_SPLITK_AL1_FULLLOAD_L1_ADJUST_MAX && stepKa > stepKb && totalActualL1Size > totalL1Size) {
        adjustCnt += 1;
        stepKa -= stepKb;
        stepKa = AlignStepKaDown(stepKa, stepKb);
        if (stepKa < stepKb) {
            break;
        }
        depthA1 = stepM * stepKa;
        actualAL1Size = runInfo.baseM * runInfo.baseK * depthA1 * aDtypeSize;
        totalActualL1Size = actualAL1Size + actualBL1Size + biasL1Size;
    }
    adjustCnt = 0;
    while (adjustCnt < SC_SPLITK_AL1_FULLLOAD_L1_ADJUST_MAX && stepN > 1UL && totalActualL1Size > totalL1Size) {
        adjustCnt += 1;
        stepN /= 2UL;
        depthB1 = stepN * stepKb * DB_SIZE;
        actualBL1Size = runInfo.baseN * runInfo.baseK * depthB1 * bDtypeSize;
        totalActualL1Size = actualAL1Size + actualBL1Size + biasL1Size;
    }
    if (totalActualL1Size > totalL1Size || stepKa < stepKb || stepKa % stepKb != 0UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad L1 still overflow after adjustment");
        return false;
    }

    runInfo.stepKa = stepKa;
    runInfo.stepN = stepN;
    runInfo.stepKb = stepKb;
    runInfo.depthA1 = depthA1;
    runInfo.depthB1 = depthB1;
    return true;
}

} // namespace

bool MatmulV3ScSplitKAl1FullLoadTiling::DoTiling(const char *opName, const MatmulV3Args &args,
    const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t aDtypeSize, uint64_t bDtypeSize, MatmulV3RunInfo &runInfo)
{
    runInfo.baseM = ops::CeilAlign(args.mValue, BASIC_ALIGN_16);
    runInfo.dbL0c = 1;

    uint64_t stepM = MathUtil::CeilDivision(args.mValue, runInfo.baseM);
    uint64_t totalL1Size = compile.l1Size + SC_SPLITK_AL1_FULLLOAD_L1_RPC_RESERVE;

    bool promotedLarge = false;
    if (!SelectBaseBlock(opName, compile, runInfo.baseM, args.nValue, args.kValue, stepM, totalL1Size,
            args.hasBias, args.isBTrans, args.aType, aDtypeSize, bDtypeSize, runInfo.dbL0c, runInfo.baseN,
            runInfo.baseK, promotedLarge)) {
        return false;
    }
    (void)promotedLarge;

    if (runInfo.baseK == 0UL) {
        uint64_t optimalBaseK = SelectOptimalBaseK(compile, runInfo.baseM, runInfo.baseN, aDtypeSize, bDtypeSize,
            runInfo.dbL0c);
        if (optimalBaseK == 0UL) {
            OP_LOGI(opName, "ScSplitKAl1FullLoad SelectOptimalBaseK failed, baseM=%lu baseN=%lu",
                runInfo.baseM, runInfo.baseN);
            return false;
        }
        runInfo.baseK = optimalBaseK;
    }

    uint64_t biasL1Size = args.hasBias ? runInfo.baseN * DATA_SIZE_FP32 : 0;
    uint64_t availableL1Size = totalL1Size - biasL1Size;

    uint64_t nCnt = MathUtil::CeilDivision(args.nValue, runInfo.baseN);
    runInfo.usedCoreNum = (nCnt <= compile.aicNum) ? nCnt : compile.aicNum;
    uint64_t singleCoreN = runInfo.baseN * MathUtil::CeilDivision(nCnt, runInfo.usedCoreNum);

    uint64_t stepKa = 0UL;
    uint64_t stepKb = 0UL;
    uint64_t stepN = 0UL;
    uint64_t depthA1 = 0UL;
    uint64_t depthB1 = 0UL;
    if (!SelectL1Steps(opName, args.isBTrans, availableL1Size, biasL1Size, stepM, args.kValue, singleCoreN,
            runInfo.baseM, runInfo.baseN, aDtypeSize, bDtypeSize, runInfo.baseK, stepKa, stepKb, stepN, depthA1,
            depthB1)) {
        return false;
    }

    runInfo.stepM = stepM;
    runInfo.stepN = stepN;
    runInfo.stepKa = stepKa;
    runInfo.stepKb = stepKb;
    runInfo.depthA1 = depthA1;
    runInfo.depthB1 = depthB1;
    runInfo.singleCoreM = args.mValue;
    runInfo.singleCoreN = singleCoreN;
    runInfo.singleCoreK = args.kValue;
    runInfo.iterateOrder = 0;

    if (!AdjustL1Overflow(opName, totalL1Size, runInfo, stepM, aDtypeSize, bDtypeSize, biasL1Size,
            stepKa, stepN, stepKb, depthA1, depthB1)) {
        return false;
    }

    OP_LOGI(opName,
        "ScSplitKAl1FullLoad tiling: baseM=%lu baseN=%lu baseK=%lu stepKa=%lu stepN=%lu stepKb=%lu "
        "depthA1=%lu depthB1=%lu usedCore=%lu singleCoreN=%lu",
        runInfo.baseM, runInfo.baseN, runInfo.baseK, runInfo.stepKa, runInfo.stepN, runInfo.stepKb,
        runInfo.depthA1, runInfo.depthB1, runInfo.usedCoreNum, runInfo.singleCoreN);
    return true;
}

bool MatmulV3ScSplitKAl1FullLoadTiling::CheckTilingOk(const char *opName, const MatmulV3RunInfo &runInfo,
    const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t aDtypeSize, uint64_t bDtypeSize)
{
    if (runInfo.usedCoreNum < 1UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: usedCoreNum is 0");
        return false;
    }
    if (runInfo.singleCoreK < runInfo.baseK || runInfo.singleCoreN < 1UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: singleCoreK/N invalid");
        return false;
    }
    if (runInfo.depthA1 < 1UL || runInfo.depthB1 < 1UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: depthA1=%lu depthB1=%lu",
            runInfo.depthA1, runInfo.depthB1);
        return false;
    }
    if (runInfo.stepN * runInfo.baseN > runInfo.singleCoreN ||
        runInfo.stepKa * runInfo.baseK > runInfo.singleCoreK) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: stepN*baseN or stepKa*baseK exceeds singleCore");
        return false;
    }
    if (runInfo.stepKa < runInfo.stepKb) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: stepKa=%lu < stepKb=%lu",
            runInfo.stepKa, runInfo.stepKb);
        return false;
    }
    if (runInfo.stepKa % runInfo.stepKb != 0UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: stepKa=%lu not divisible by stepKb=%lu",
            runInfo.stepKa, runInfo.stepKb);
        return false;
    }
    if (runInfo.depthB1 != runInfo.stepN * runInfo.stepKb * DB_SIZE) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: depthB1=%lu != stepN*stepKb*db", runInfo.depthB1);
        return false;
    }
    if (runInfo.baseK < SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K ||
        runInfo.baseK % SC_SPLITK_AL1_FULLLOAD_BASE_K_ALIGN != 0UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: baseK=%lu invalid align", runInfo.baseK);
        return false;
    }
    if (!IsL0CubeBlockFit(runInfo.baseM, runInfo.baseN, runInfo.baseK, compile.l0ASize, compile.l0BSize,
            aDtypeSize, bDtypeSize)) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: L0A/L0B block overflow");
        return false;
    }
    if (!IsL0CFit(runInfo.baseM, runInfo.baseN, compile.l0CSize, runInfo.dbL0c)) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: L0C overflow");
        return false;
    }
    return true;
}

} // namespace matmul_v3
} // namespace optiling

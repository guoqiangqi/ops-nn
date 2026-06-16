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

constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_L1_RATIO_A = 1UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_L1_RATIO_B = 2UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_L1_RATIO_SUM =
    SC_SPLITK_AL1_FULLLOAD_L1_RATIO_A + SC_SPLITK_AL1_FULLLOAD_L1_RATIO_B;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_L1_RPC_RESERVE = 256UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_TARGET_BASE_K = 64UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K = BASIC_ALIGN_16;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_LARGE_BASE_N_384 = 384UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_MIN_CORE_FOR_512 = 16UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_MIN_CORE_FOR_384 = 20UL;
constexpr uint64_t SC_SPLITK_AL1_FULLLOAD_L1_ADJUST_MAX = 3UL;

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
    return ops::FloorAlign(std::min(maxKa, maxKb), BASIC_ALIGN_16);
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

bool ShouldPromoteLargeBaseN(uint64_t tryBaseN, const NStripSplitInfo &splitInfo)
{
    if (tryBaseN == BASIC_ALIGN_512) {
        return splitInfo.usedCoreNum >= SC_SPLITK_AL1_FULLLOAD_MIN_CORE_FOR_512 &&
            (splitInfo.tailCoreNum == 0UL || splitInfo.headCoreNum >= splitInfo.tailCoreNum);
    }
    if (tryBaseN == SC_SPLITK_AL1_FULLLOAD_LARGE_BASE_N_384) {
        return splitInfo.usedCoreNum >= SC_SPLITK_AL1_FULLLOAD_MIN_CORE_FOR_384 && splitInfo.tailCoreNum > 0UL &&
            splitInfo.headCoreNum > 2UL * splitInfo.tailCoreNum;
    }
    return false;
}

bool TryFitBaseBlock(const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM, uint64_t tryBaseN,
    uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c, uint64_t &outBaseK)
{
    if (tryBaseN > CalcMaxBaseNForL0C(compile.l0CSize, baseM, dbL0c)) {
        return false;
    }
    uint64_t maxBaseK = CalcMaxBaseKForL0Db(compile.l0ASize, compile.l0BSize, baseM, tryBaseN,
        aDtypeSize, bDtypeSize);
    if (maxBaseK < SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K) {
        return false;
    }
    uint64_t tryBaseK = std::min(SC_SPLITK_AL1_FULLLOAD_TARGET_BASE_K, maxBaseK);
    for (; tryBaseK >= SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K; tryBaseK -= BASIC_ALIGN_16) {
        if (IsL0CubeBlockFit(baseM, tryBaseN, tryBaseK, compile.l0ASize, compile.l0BSize,
                aDtypeSize, bDtypeSize) && IsL0CFit(baseM, tryBaseN, compile.l0CSize, dbL0c)) {
            outBaseK = tryBaseK;
            return true;
        }
        if (tryBaseK == SC_SPLITK_AL1_FULLLOAD_MIN_BASE_K) {
            break;
        }
    }
    return false;
}

bool SelectBaseBlock(const char *opName, const ScSplitKAl1FullLoadCompileCtx &compile, uint64_t baseM,
    uint64_t nValue, ge::DataType aType, uint64_t aDtypeSize, uint64_t bDtypeSize, uint64_t dbL0c,
    uint64_t &outBaseN, uint64_t &outBaseK, bool &promotedLarge)
{
    promotedLarge = false;
    const uint64_t largeCandidates[] = {BASIC_ALIGN_512, SC_SPLITK_AL1_FULLLOAD_LARGE_BASE_N_384};
    for (uint64_t tryBaseN : largeCandidates) {
        uint64_t tryBaseK = 0UL;
        if (!TryFitBaseBlock(compile, baseM, tryBaseN, aDtypeSize, bDtypeSize, dbL0c, tryBaseK)) {
            continue;
        }
        NStripSplitInfo splitInfo = CalcNStripSplitInfo(nValue, tryBaseN, compile.aicNum);
        if (!ShouldPromoteLargeBaseN(tryBaseN, splitInfo)) {
            continue;
        }
        outBaseN = tryBaseN;
        outBaseK = tryBaseK;
        promotedLarge = true;
        OP_LOGI(opName,
            "ScSplitKAl1FullLoad promote baseN=%lu baseK=%lu nCnt=%lu usedCore=%lu head=%lu tail=%lu",
            outBaseN, outBaseK, splitInfo.nCnt, splitInfo.usedCoreNum, splitInfo.headCoreNum,
            splitInfo.tailCoreNum);
        return true;
    }

    const uint64_t fp16Candidates[] = {BASIC_BLOCK_SIZE_256, BASIC_BLOCK_SIZE_128};
    const uint64_t fp32Candidates[] = {BASIC_BLOCK_SIZE_128, BASIC_BLOCK_SIZE_64};
    const uint64_t *candidates = (aType == ge::DT_FLOAT) ? fp32Candidates : fp16Candidates;
    constexpr size_t candidateCnt = 2;

    for (size_t i = 0; i < candidateCnt; ++i) {
        uint64_t tryBaseK = 0UL;
        if (TryFitBaseBlock(compile, baseM, candidates[i], aDtypeSize, bDtypeSize, dbL0c, tryBaseK)) {
            outBaseN = candidates[i];
            outBaseK = tryBaseK;
            return true;
        }
    }
    OP_LOGI(opName, "ScSplitKAl1FullLoad SelectBaseBlock failed, baseM=%lu maxBaseNByL0C=%lu",
        baseM, CalcMaxBaseNForL0C(compile.l0CSize, baseM, dbL0c));
    return false;
}

uint64_t CapStepKa(uint64_t stepKa, uint64_t kValue, uint64_t baseK)
{
    uint64_t maxStepKa = kValue / baseK;
    if (maxStepKa >= 2UL) {
        maxStepKa = ops::FloorAlign(maxStepKa, 2UL);
    } else {
        maxStepKa = 1UL;
    }
    stepKa = std::min(stepKa, maxStepKa);
    return stepKa >= 1UL ? stepKa : 1UL;
}

uint64_t PickStepKb(uint64_t stepKa, uint64_t stepKbLimit)
{
    stepKbLimit = ops::FloorAlign(stepKbLimit, 2UL);
    if (stepKbLimit < 2UL) {
        stepKbLimit = 2UL;
    }
    for (uint64_t candidate = stepKbLimit; candidate >= 2UL; candidate -= 2UL) {
        if (stepKa % candidate == 0UL) {
            return candidate;
        }
    }
    return 2UL;
}

void CalcStepNAndKb(const char *opName, uint64_t maxDepthB1, uint64_t singleCoreN, uint64_t baseN,
    uint64_t stepKa, uint64_t &stepN, uint64_t &stepKb)
{
    stepKb = 2UL;
    stepN = maxDepthB1 / (stepKb * DB_SIZE);
    stepN = ops::FloorAlign(stepN, 2UL);
    if (stepN < 2UL) {
        stepN = 2UL;
    }

    uint64_t maxStepN = singleCoreN / baseN;
    if (maxStepN >= 2UL) {
        maxStepN = ops::FloorAlign(maxStepN, 2UL);
    } else {
        maxStepN = 1UL;
    }
    stepN = std::min(stepN, maxStepN);
    if (stepN < 1UL) {
        stepN = 1UL;
    }

    if (singleCoreN > baseN) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad force stepN=1: singleCoreN=%lu baseN=%lu", singleCoreN, baseN);
        stepN = 1UL;
    }

    stepKb = PickStepKb(stepKa, maxDepthB1 / (stepN * DB_SIZE));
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
    while (adjustCnt < SC_SPLITK_AL1_FULLLOAD_L1_ADJUST_MAX && stepKa > 1UL && totalActualL1Size > totalL1Size) {
        adjustCnt += 1;
        stepKa /= 2UL;
        depthA1 = stepM * stepKa;
        actualAL1Size = runInfo.baseM * runInfo.baseK * depthA1 * aDtypeSize;
        totalActualL1Size = actualAL1Size + actualBL1Size + biasL1Size;
    }
    adjustCnt = 0;
    while (adjustCnt < SC_SPLITK_AL1_FULLLOAD_L1_ADJUST_MAX && stepN > 1UL && totalActualL1Size > totalL1Size) {
        adjustCnt += 1;
        stepN /= 2UL;
        depthB1 = stepKb * stepN * DB_SIZE;
        actualBL1Size = runInfo.baseN * runInfo.baseK * depthB1 * bDtypeSize;
        totalActualL1Size = actualAL1Size + actualBL1Size + biasL1Size;
    }
    if (totalActualL1Size > totalL1Size) {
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

    bool promotedLarge = false;
    if (!SelectBaseBlock(opName, compile, runInfo.baseM, args.nValue, args.aType, aDtypeSize, bDtypeSize,
            runInfo.dbL0c, runInfo.baseN, runInfo.baseK, promotedLarge)) {
        return false;
    }
    (void)promotedLarge;

    uint64_t baseBlockASize = runInfo.baseM * runInfo.baseK * aDtypeSize;
    uint64_t baseBlockBSize = runInfo.baseN * runInfo.baseK * bDtypeSize;
    uint64_t totalL1Size = compile.l1Size + SC_SPLITK_AL1_FULLLOAD_L1_RPC_RESERVE;
    uint64_t biasL1Size = args.hasBias ? runInfo.baseN * DATA_SIZE_FP32 : 0;
    uint64_t availableL1Size = totalL1Size - biasL1Size;

    uint64_t maxDepthA1 = availableL1Size / (SC_SPLITK_AL1_FULLLOAD_L1_RATIO_SUM * baseBlockASize);
    uint64_t maxDepthB1 = (availableL1Size * SC_SPLITK_AL1_FULLLOAD_L1_RATIO_B) /
        (SC_SPLITK_AL1_FULLLOAD_L1_RATIO_SUM * baseBlockBSize);
    maxDepthA1 = ops::FloorAlign(maxDepthA1, 2UL);
    maxDepthB1 = ops::FloorAlign(maxDepthB1, 2UL);
    if (maxDepthA1 < 2UL) {
        maxDepthA1 = 2UL;
    }
    if (maxDepthB1 < 2UL) {
        maxDepthB1 = 2UL;
    }

    uint64_t stepM = MathUtil::CeilDivision(args.mValue, runInfo.baseM);
    uint64_t stepKa = ops::FloorAlign(maxDepthA1 / stepM, 2UL);
    if (stepKa < 2UL) {
        stepKa = 2UL;
    }
    stepKa = CapStepKa(stepKa, args.kValue, runInfo.baseK);

    uint64_t nCnt = MathUtil::CeilDivision(args.nValue, runInfo.baseN);
    runInfo.usedCoreNum = (nCnt <= compile.aicNum) ? nCnt : compile.aicNum;
    uint64_t singleCoreN = runInfo.baseN * MathUtil::CeilDivision(nCnt, runInfo.usedCoreNum);

    uint64_t stepN = 0UL;
    uint64_t stepKb = 0UL;
    CalcStepNAndKb(opName, maxDepthB1, singleCoreN, runInfo.baseN, stepKa, stepN, stepKb);

    uint64_t depthA1 = stepM * stepKa;
    uint64_t depthB1 = stepN * stepKb * DB_SIZE;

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
    if (runInfo.stepKa % runInfo.stepKb != 0UL) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: stepKa=%lu not divisible by stepKb=%lu",
            runInfo.stepKa, runInfo.stepKb);
        return false;
    }
    if (runInfo.depthB1 != runInfo.stepN * runInfo.stepKb * DB_SIZE) {
        OP_LOGI(opName, "ScSplitKAl1FullLoad check failed: depthB1=%lu != stepN*stepKb*db", runInfo.depthB1);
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

void MatmulV3ScSplitKAl1FullLoadTiling::ClearMixNd2NzIfNeeded(const char *opName, MatmulV3Args &args)
{
    if (!args.nd2nzA && !args.nd2nzB) {
        return;
    }
    OP_LOGI(opName, "ScSplitKAl1FullLoad disable mix nd2nz (nd2nzA=%u nd2nzB=%u), use tilingKey 65569",
        static_cast<uint32_t>(args.nd2nzA), static_cast<uint32_t>(args.nd2nzB));
    args.nd2nzA = false;
    args.nd2nzB = false;
}

} // namespace matmul_v3
} // namespace optiling

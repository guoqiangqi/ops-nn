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
 * \file base_block_calculator.cpp
 * \brief
 */
#include "base_block_calculator.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "platform/soc_spec.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include "util/math_util.h"

namespace {
constexpr uint64_t PER_BLOCK_BASE_SIZE_256 = 256UL;
// Reject candidates whose baseN is not 128-wide when K is below this byte-scaled threshold.
constexpr uint64_t LOAD_BALANCE_BASE_N_128_ALIGN_K_THRESHOLD = 2560UL;
// Two/three-round grids use the original search; larger grids require stricter transfer alignment.
constexpr uint64_t LOAD_BALANCE_SMALL_ROUND_LIMIT = 3UL;
// Rebalance M/N split when one base dimension is at least twice the other.
constexpr uint64_t BASEM_BASEN_RATIO = 2UL;
// Oversized baseK candidates are halved above this supported tiling range.
constexpr uint64_t BASEK_LIMIT = 4095UL;
// Use one 256-byte K-split alignment for every StreamK layout and input type.
constexpr uint64_t STREAMK_INNER_K_GM_ALIGN_SIZE = 256UL;
constexpr uint32_t DOUBLE_CORE_NUM = 2U;
// Epsilon for comparing score ratios during base-block search.
constexpr double SCORE_COMPARE_EPS = 1e-12;
constexpr uint32_t SMALL_MN_EXPAND_RATIO = 3U;
// Do not switch a Cube/MX tile across the compute/memory roofline on a marginal estimate.  The margin absorbs
// cache/pipeline effects that are not represented by the per-K tile arithmetic-intensity model.
constexpr double LOAD_BALANCE_ROOFLINE_MARGIN = 0.05;
constexpr double FOUR_BIT_DTYPE_BYTES = 0.5;

// ---- DAV_9201(960DT) load-balance base-block search constants (ported from ops-nn-dev) ----
// Pertoken results are produced by one AIV on 9201: cap the base tile area for a single vector pass.
constexpr uint32_t LB_BASIC_BLOCK_LIMIT_ONE_VECTOR = 32768; // 128 * 256
constexpr uint64_t LB_MAX_BASEM_ONE_VECTOR = 128UL;
// L0C size for which M/N of one 256x256 tile must be split to keep baseK in L0A.
constexpr uint64_t LB_SPLITMN_LOC_SIZE = 512UL * 1024UL;
constexpr double LB_DOUBLE_EQUAL_EPS = 0.00001;
// A full-load tile may occupy at most half of L1 so B-side data still fits.
constexpr uint64_t LB_AFULLLOAD_SINGLE_CORE_A_SCALER = 2UL;
// Fallback baseK candidates ordered from large to small.
const std::vector<uint64_t> LB_BASE_K_CANDIDATE = {256UL, 128UL, 64UL, 32UL};
// Platform spec defaults when the platform info does not provide the entries (v120/950-like values).
constexpr uint64_t LB_DEFAULT_FREQ_MHZ = 1650UL;
constexpr uint64_t LB_DEFAULT_DDR_RATE = 31UL;
constexpr uint64_t LB_DEFAULT_L2_RATE = 100UL;
constexpr uint64_t LB_DEFAULT_CORE_CNT = 32UL;
constexpr uint64_t LB_KB_SIZE = 1024UL;

uint64_t GetNextLoadBalanceBase(uint64_t curBase, uint64_t baseAlign)
{
    if (curBase <= baseAlign) {
        return 0UL;
    }
    return curBase - baseAlign;
}

bool IsScoreEqual(double lhs, double rhs) { return lhs + SCORE_COMPARE_EPS >= rhs && rhs + SCORE_COMPARE_EPS >= lhs; }

// 平台规格字符串转数值，非法/负值/未完全解析时回退默认值（与 ops-nn-dev StrToIntWithDefault 语义一致）。
int64_t LbStrToIntWithDefault(const std::string& str, int64_t defaultValue)
{
    if (str.empty()) {
        return defaultValue;
    }
    try {
        size_t pos = 0;
        long long parsed = std::stoll(str, &pos, 10); // 10: 十进制
        if (pos != str.size() || parsed < 0) {
            return defaultValue;
        }
        return static_cast<int64_t>(parsed);
    } catch (const std::exception&) {
        return defaultValue;
    }
}

double GetBaseShapeScore(uint64_t baseM, uint64_t baseN)
{
    // Smaller ratio means the M/N split is closer to square.
    return static_cast<double>(std::max(baseM, baseN)) / std::min(baseM, baseN);
}

double GetMemoryComputeScore(uint64_t baseM, uint64_t baseN)
{
    // This is (baseM + baseN) / (baseM * baseN); lower means smaller baseM + baseN for the same output area.
    return (static_cast<double>(baseM) + baseN) / (static_cast<double>(baseM) * baseN);
}

double GetDtypeBytes(ge::DataType dtype)
{
    if (dtype == ge::DT_INT4 || dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2) {
        return FOUR_BIT_DTYPE_BYTES;
    }
    return static_cast<double>(ge::GetSizeByDataType(dtype));
}

double GetTileArithmeticIntensity(uint64_t baseM, uint64_t baseN, ge::DataType aDtype, ge::DataType bDtype)
{
    const double aBytesPerK = static_cast<double>(baseM) * GetDtypeBytes(aDtype);
    const double bBytesPerK = static_cast<double>(baseN) * GetDtypeBytes(bDtype);
    const double bytesPerK = aBytesPerK + bBytesPerK;
    return bytesPerK > 0.0 ? static_cast<double>(baseM) * baseN / bytesPerK : 0.0;
}

} // namespace

namespace optiling {

using Ops::NN::MathUtil;

uint64_t GetStreamKSingleCoreKAlignSize(ge::DataType inputDtype)
{
    return GetShapeWithDataType(STREAMK_INNER_K_GM_ALIGN_SIZE, inputDtype);
}

BaseBlockCalculator::BaseBlockCalculator(const QuantBatchMatmulInfo& inputParams,
                                         const QuantBatchMatmulV3CompileInfo& compileInfo, uint64_t batchCoreCnt,
                                         fe::PlatFormInfos* platformInfo)
    : inputParams_(inputParams), compileInfo_(compileInfo), batchCoreCnt_(batchCoreCnt), platformInfo_(platformInfo)
{}

bool BaseBlockCalculator::Compute(BaseBlockMode mode)
{
    baseBlockRes_ = BaseBlockRes();
    if (!ValidateInput()) {
        return false;
    }
    switch (mode) {
        case BaseBlockMode::PERBLOCK:
            ComputeBaseBlockPerblock();
            break;
        case BaseBlockMode::MMAD_S8S4:
            ComputeBaseBlockMmadS8S4();
            break;
        case BaseBlockMode::STREAMK:
            if (!ComputeBaseBlockStreamK()) {
                return false;
            }
            break;
        case BaseBlockMode::LOAD_BALANCE:
            // DAV_9201(960DT)专用：负载均衡基块搜索为完整独立流程，不再叠加3510的小shape调整。
            if (!ComputeBaseBlockLoadBalance()) {
                return false;
            }
            break;
        case BaseBlockMode::DEFAULT:
        default:
            ComputeBaseBlockDefault();
            break;
    }
    // StreamK base block is bound to split-K scheduling. ASWT base optimization can change baseM/baseN without
    // recomputing streamKCnt and singleCoreK, so skip those adjustments and use the common validation below.
    // LOAD_BALANCE already folds the small-shape rearrange and the balance search inside its own flow.
    if (mode != BaseBlockMode::STREAMK && mode != BaseBlockMode::LOAD_BALANCE) {
        if (!OptimizeBaseBlockForCoreUtilization(mode)) {
            OP_LOGE(inputParams_.opName, "Failed to adjust base block.");
            return false;
        }
        OptimizeBaseBlockForLoadBalance(mode);
    }
    return ValidateBaseBlock();
}

const BaseBlockRes& BaseBlockCalculator::GetOutput() const { return baseBlockRes_; }

bool BaseBlockCalculator::ValidateInput() const
{
    OP_TILING_CHECK(
        inputParams_.mSize == 0UL || inputParams_.nSize == 0UL || inputParams_.kSize == 0UL,
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "Invalid BaseBlockCalculator shape: M(%lu), N(%lu) and K(%lu) should be greater than 0.",
                              inputParams_.mSize, inputParams_.nSize, inputParams_.kSize),
        return false);
    OP_TILING_CHECK(
        compileInfo_.aicNum == 0UL || batchCoreCnt_ == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "Invalid BaseBlockCalculator input: aicNum(%lu) and batchCoreCnt(%lu) should be greater than 0.",
            static_cast<uint64_t>(compileInfo_.aicNum), batchCoreCnt_),
        return false);
    uint64_t baseMAlignSize = GetBaseMAlignSize();
    uint64_t baseNAlignSize = GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE);
    uint64_t baseKAlignSize = GetBaseKAlignSize();
    OP_TILING_CHECK(
        baseMAlignSize == 0UL || baseNAlignSize == 0UL || baseKAlignSize == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "Invalid BaseBlockCalculator divisor: baseMAlignSize(%lu), baseNAlignSize(%lu) and baseKAlignSize(%lu) "
            "should be greater than 0.",
            baseMAlignSize, baseNAlignSize, baseKAlignSize),
        return false);
    return true;
}

bool BaseBlockCalculator::ValidateBaseBlock() const
{
    OP_TILING_CHECK(baseBlockRes_.baseM == 0UL || baseBlockRes_.baseN == 0UL || baseBlockRes_.baseK == 0UL,
                    CUBE_INNER_ERR_REPORT(
                        inputParams_.opName,
                        "BaseM, baseN and baseK should be greater than 0, but baseM: %lu, baseN: %lu, baseK: %lu.",
                        baseBlockRes_.baseM, baseBlockRes_.baseN, baseBlockRes_.baseK),
                    return false);
    return true;
}

void BaseBlockCalculator::ComputeBaseBlockDefault()
{
    baseBlockRes_.baseM = ops::CeilAlign(std::min(inputParams_.mSize, qmmv3_tiling_const::BASIC_BLOCK_SIZE_256),
                                         GetBaseMAlignSize());
    baseBlockRes_.baseN = ops::CeilAlign(std::min(inputParams_.nSize, qmmv3_tiling_const::BASIC_BLOCK_SIZE_256),
                                         GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));

    uint64_t baseKDefaultSize = GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_128, inputParams_.aDtype);
    baseBlockRes_.baseK = ops::CeilAlign(std::min(baseKDefaultSize, inputParams_.kSize), GetBaseKAlignSize());
}

void BaseBlockCalculator::ComputeBaseBlockPerblock()
{
    if (inputParams_.mSize <= qmmv3_tiling_const::PER_BLOCK_SIZE ||
        inputParams_.mSize % qmmv3_tiling_const::PER_BLOCK_SIZE != 0UL) {
        baseBlockRes_.baseM = inputParams_.groupSizeM == 1UL &&
                                      inputParams_.mSize < qmmv3_tiling_const::PER_BLOCK_SIZE ?
                                  ops::CeilAlign(inputParams_.mSize, GetBaseMAlignSize()) :
                                  qmmv3_tiling_const::PER_BLOCK_SIZE;
        baseBlockRes_.baseN = inputParams_.nSize % qmmv3_tiling_const::PER_BLOCK_SIZE == 0UL ?
                                  PER_BLOCK_BASE_SIZE_256 :
                                  qmmv3_tiling_const::PER_BLOCK_SIZE;
    } else {
        baseBlockRes_.baseM = PER_BLOCK_BASE_SIZE_256;
        baseBlockRes_.baseN = qmmv3_tiling_const::PER_BLOCK_SIZE;
    }
    baseBlockRes_.baseK = qmmv3_tiling_const::PER_BLOCK_SIZE;
}

void BaseBlockCalculator::ComputeBaseBlockMmadS8S4()
{
    baseBlockRes_.baseM = ops::CeilAlign(std::min(inputParams_.mSize, qmmv3_tiling_const::BASIC_BLOCK_SIZE_256),
                                         GetBaseMAlignSize());
    baseBlockRes_.baseN = ops::CeilAlign(std::min(inputParams_.nSize, qmmv3_tiling_const::BASIC_BLOCK_SIZE_256),
                                         GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));

    uint64_t basicBlockSizeA = qmmv3_tiling_const::BASIC_BLOCK_SIZE_128;
    uint64_t basicBlockSizeB = qmmv3_tiling_const::BASIC_BLOCK_SIZE_128;
    if (baseBlockRes_.baseM != 0UL &&
        compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / baseBlockRes_.baseM >=
            qmmv3_tiling_const::BASIC_BLOCK_SIZE_256) {
        basicBlockSizeA = qmmv3_tiling_const::BASIC_BLOCK_SIZE_256;
    }
    if (baseBlockRes_.baseN != 0UL &&
        compileInfo_.l0bSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / baseBlockRes_.baseN >=
            qmmv3_tiling_const::BASIC_BLOCK_SIZE_256) {
        basicBlockSizeB = qmmv3_tiling_const::BASIC_BLOCK_SIZE_256;
    }
    uint64_t minBaseK = std::min(std::min(GetShapeWithDataType(basicBlockSizeA, inputParams_.aDtype),
                                          GetShapeWithDataType(basicBlockSizeB, inputParams_.bDtype)),
                                 inputParams_.kSize);
    uint64_t maxAlignSize = std::max(GetBaseKAlignSize(),
                                     GetShapeWithDataType(qmmv3_tiling_const::CUBE_REDUCE_BLOCK, inputParams_.bDtype));
    baseBlockRes_.baseK = ops::CeilAlign(minBaseK, maxAlignSize);
}

bool BaseBlockCalculator::InitStreamKBaseBlock()
{
    baseBlockRes_.baseM = ops::CeilAlign(std::min(inputParams_.mSize, qmmv3_tiling_const::BASIC_BLOCK_SIZE_256),
                                         GetBaseMAlignSize());
    baseBlockRes_.baseN = ops::CeilAlign(std::min(inputParams_.nSize, qmmv3_tiling_const::BASIC_BLOCK_SIZE_256),
                                         GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));
    OP_TILING_CHECK(baseBlockRes_.baseM == 0UL || baseBlockRes_.baseN == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid StreamK base divisor: baseM(%lu), baseN(%lu).",
                                          baseBlockRes_.baseM, baseBlockRes_.baseN),
                    return false);

    baseBlockRes_.mCnt = MathUtil::CeilDivision(inputParams_.mSize, baseBlockRes_.baseM);
    baseBlockRes_.nCnt = MathUtil::CeilDivision(inputParams_.nSize, baseBlockRes_.baseN);
    baseBlockRes_.preSplitKBlockCnt = batchCoreCnt_ * baseBlockRes_.mCnt * baseBlockRes_.nCnt;
    return true;
}

bool BaseBlockCalculator::UpdateSmallMnStreamKBase()
{
    if (baseBlockRes_.mCnt > compileInfo_.aicNum / SMALL_MN_EXPAND_RATIO &&
        baseBlockRes_.mCnt < compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF) {
        baseBlockRes_.mCnt = compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF;
    }
    if (baseBlockRes_.nCnt > compileInfo_.aicNum / SMALL_MN_EXPAND_RATIO &&
        baseBlockRes_.nCnt < compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF) {
        baseBlockRes_.nCnt = compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF;
    }
    baseBlockRes_.baseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, baseBlockRes_.mCnt),
                                         GetBaseMAlignSize());
    baseBlockRes_.baseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, baseBlockRes_.nCnt),
                                         GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));
    baseBlockRes_.preSplitKBlockCnt = batchCoreCnt_ * baseBlockRes_.mCnt * baseBlockRes_.nCnt;
    OP_TILING_CHECK(
        baseBlockRes_.preSplitKBlockCnt == 0UL,
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid StreamK preSplitKBlockCnt should be greater than 0."),
        return false);
    baseBlockRes_.streamKCnt = std::max(compileInfo_.aicNum / baseBlockRes_.preSplitKBlockCnt, 1UL);
    baseBlockRes_.singleCoreK = MathUtil::CeilDivision(inputParams_.kSize, baseBlockRes_.streamKCnt);
    return true;
}

void BaseBlockCalculator::UpdateTailStreamKBase()
{
    uint64_t tailMnCnt = baseBlockRes_.preSplitKBlockCnt % compileInfo_.aicNum;
    if (tailMnCnt == 0UL) {
        baseBlockRes_.streamKCnt = 1UL;
        baseBlockRes_.singleCoreK = inputParams_.kSize;
        return;
    }
    baseBlockRes_.streamKCnt = std::max(compileInfo_.aicNum / tailMnCnt, 1UL);
    uint64_t skSingleCoreK = MathUtil::CeilDivision(inputParams_.kSize, baseBlockRes_.streamKCnt);
    baseBlockRes_.streamKCnt = MathUtil::CeilDivision(inputParams_.kSize, skSingleCoreK);
    baseBlockRes_.singleCoreK = skSingleCoreK;
}

bool BaseBlockCalculator::FinalizeStreamKBaseK()
{
    uint64_t baseKAlignValue = GetBaseKAlignSize();
    uint64_t singleCoreKAlignValue = GetStreamKSingleCoreKAlignSize(inputParams_.aDtype);
    baseBlockRes_.singleCoreK = ops::CeilAlign(baseBlockRes_.singleCoreK, singleCoreKAlignValue);
    OP_TILING_CHECK(baseBlockRes_.singleCoreK == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid StreamK singleCoreK should be greater than 0."),
                    return false);
    baseBlockRes_.streamKCnt = MathUtil::CeilDivision(inputParams_.kSize, baseBlockRes_.singleCoreK);

    uint64_t kValueMax = GetShapeWithDataType(compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM,
                                              inputParams_.aDtype) /
                         std::max(baseBlockRes_.baseM, baseBlockRes_.baseN);
    kValueMax = ops::FloorAlign(kValueMax, baseKAlignValue);
    OP_TILING_CHECK(
        kValueMax == 0UL,
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "Invalid StreamK L0A capacity: l0aSize(%lu), baseM(%lu), baseN(%lu), baseKAlign(%lu).",
                              compileInfo_.l0aSize, baseBlockRes_.baseM, baseBlockRes_.baseN, baseKAlignValue),
        return false);
    uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, baseKAlignValue);
    baseBlockRes_.baseK = std::min(std::min(baseBlockRes_.singleCoreK, kValueMax), kValueAlign);
    baseBlockRes_.useTailWinLogic = false;
    return true;
}

bool BaseBlockCalculator::ComputeBaseBlockStreamK()
{
    if (!InitStreamKBaseBlock()) {
        return false;
    }
    if (baseBlockRes_.preSplitKBlockCnt <= compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF) {
        return UpdateSmallMnStreamKBase() && FinalizeStreamKBaseK();
    }
    UpdateTailStreamKBase();
    return FinalizeStreamKBaseK();
}

uint64_t BaseBlockCalculator::GetBaseMAlignSize() const
{
    return inputParams_.transA ? GetShapeWithDataType(qmmv3_tiling_const::L1_ALIGN_SIZE, inputParams_.aDtype) :
                                 qmmv3_tiling_const::CUBE_BLOCK;
}

uint64_t BaseBlockCalculator::GetBaseNAlignSize(uint64_t innerAlignSize) const
{
    return inputParams_.transB ? qmmv3_tiling_const::CUBE_BLOCK :
                                 GetShapeWithDataType(innerAlignSize, inputParams_.bDtype);
}

uint64_t BaseBlockCalculator::GetBaseKAlignSize() const
{
    return inputParams_.isMxPerGroup ? qmmv3_tiling_const::MXFP_DIVISOR_SIZE :
                                       GetShapeWithDataType(qmmv3_tiling_const::CUBE_REDUCE_BLOCK, inputParams_.aDtype);
}

bool BaseBlockCalculator::OptimizeBaseBlockForCoreUtilization(BaseBlockMode mode)
{
    uint64_t oriBlock = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, baseBlockRes_.baseM) *
                        ops::CeilDiv(inputParams_.nSize, baseBlockRes_.baseN);
    if (oriBlock >= compileInfo_.aicNum) {
        return true;
    }
    switch (compileInfo_.npuArch) {
        case NpuArch::DAV_3510:
        case NpuArch::DAV_9201: // 960DT reuses the DAV_3510 base-block adjustment.
            return mode == BaseBlockMode::PERBLOCK ? AdjustBaseBlockPerblock() : AdjustBaseBlockDefault();
        case NpuArch::DAV_RESV:
            return AdjustBaseBlockMmadS8S4(oriBlock);
        default:
            OP_LOGE(inputParams_.opName,
                    "Failed to find the AdjustBaseBlock function for the current NPU architecture.");
            return false;
    }
}

void BaseBlockCalculator::OptimizeBaseBlockForLoadBalance(BaseBlockMode mode)
{
    const bool enableLoadBalance = inputParams_.isMxPerGroup || mode == BaseBlockMode::CUBE_BASIC;
    if (!enableLoadBalance || compileInfo_.npuArch != NpuArch::DAV_3510) {
        return;
    }
    // For pure Cube K-inner operands, conservatively keep the original base below the unscaled K threshold.
    // This initial guard compares K elements directly, without converting them to bytes.
    if (mode == BaseBlockMode::CUBE_BASIC && (!inputParams_.transA || inputParams_.transB) &&
        inputParams_.kSize < qmmv3_tiling_const::L2_ALIGN_SIZE) {
        return;
    }
    uint64_t roundLimit = GetSingleCoreMaxRound(baseBlockRes_.baseM, baseBlockRes_.baseN);
    // Keep single-round grids unchanged; candidates beyond the original two/three-round window are guarded below.
    if (roundLimit == 1UL) {
        return;
    }
    uint64_t originLastRoundBlockCnt = GetLastRoundBlockCnt(baseBlockRes_.baseM, baseBlockRes_.baseN);
    if (originLastRoundBlockCnt == 0UL) {
        return;
    }
    const uint64_t originLastRoundUsedCore = originLastRoundBlockCnt *
                                             (static_cast<uint64_t>(compileInfo_.aicNum) / originLastRoundBlockCnt);
    const double originMemoryComputeScore = GetMemoryComputeScore(baseBlockRes_.baseM, baseBlockRes_.baseN);
    uint64_t bestBaseM = baseBlockRes_.baseM;
    uint64_t bestBaseN = baseBlockRes_.baseN;
    SearchLoadBalanceBaseBlock(roundLimit, originLastRoundUsedCore, originMemoryComputeScore, bestBaseM, bestBaseN);
    ApplyLoadBalanceBase(bestBaseM, bestBaseN);
}

void BaseBlockCalculator::SearchLoadBalanceBaseBlock(uint64_t roundLimit, uint64_t originLastRoundUsedCore,
                                                     double originMemoryComputeScore, uint64_t& bestBaseM,
                                                     uint64_t& bestBaseN) const
{
    // Treat the current physical block as the baseline for every supported template.  A candidate must improve
    // balance, or improve the memory/compute tie-breaker at equal balance.
    double balanceRate = GetBalanceRate(baseBlockRes_.baseM, baseBlockRes_.baseN);
    double memoryComputeScore = originMemoryComputeScore;
    uint64_t baseMAlignNum = inputParams_.transA ?
                                 GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype) :
                                 qmmv3_tiling_const::CUBE_BLOCK;
    uint64_t baseNAlignNum = GetBaseNAlignSize(qmmv3_tiling_const::L2_ALIGN_SIZE);
    uint64_t searchBaseM = ops::CeilAlign(baseBlockRes_.baseM, baseMAlignNum);
    uint64_t searchBaseN = ops::CeilAlign(baseBlockRes_.baseN, baseNAlignNum);
    for (uint64_t curBaseM = searchBaseM; curBaseM != 0UL; curBaseM = GetNextLoadBalanceBase(curBaseM, baseMAlignNum)) {
        for (uint64_t curBaseN = searchBaseN; curBaseN != 0UL;
             curBaseN = GetNextLoadBalanceBase(curBaseN, baseNAlignNum)) {
            // The kernel uses the real-axis aligned block when an L2-aligned search point exceeds M/N.  Score that
            // effective block directly so selection and application do not evaluate different geometries.
            const uint64_t effectiveBaseM = curBaseM > inputParams_.mSize ?
                                                ops::CeilAlign(inputParams_.mSize, GetBaseMAlignSize()) :
                                                curBaseM;
            const uint64_t effectiveBaseN = curBaseN > inputParams_.nSize ?
                                                ops::CeilAlign(inputParams_.nSize,
                                                               GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE)) :
                                                curBaseN;
            uint64_t curRound = GetSingleCoreMaxRound(effectiveBaseM, effectiveBaseN);
            // Decreasing baseN only increases tile count in this loop, so later candidates will not recover.
            if (curRound > roundLimit) {
                break;
            }
            if (ShouldSkipLoadBalanceCandidate(effectiveBaseM, effectiveBaseN, roundLimit, originLastRoundUsedCore,
                                               originMemoryComputeScore)) {
                continue;
            }
            double curBalanceRate = GetBalanceRate(effectiveBaseM, effectiveBaseN);
            double curMemoryComputeScore = GetMemoryComputeScore(effectiveBaseM, effectiveBaseN);
            // Pick higher curBalanceRate first; use memory-compute score only as a tie-breaker.
            bool balanceBetter = curBalanceRate > balanceRate + SCORE_COMPARE_EPS;
            bool memoryComputeBetter = IsScoreEqual(curBalanceRate, balanceRate) &&
                                       curMemoryComputeScore + SCORE_COMPARE_EPS < memoryComputeScore;
            if (balanceBetter || memoryComputeBetter) {
                bestBaseM = effectiveBaseM;
                bestBaseN = effectiveBaseN;
                balanceRate = curBalanceRate;
                memoryComputeScore = curMemoryComputeScore;
            }
        }
    }
}

bool BaseBlockCalculator::ShouldSkipLoadBalanceCandidate(uint64_t curBaseM, uint64_t curBaseN, uint64_t roundLimit,
                                                         uint64_t originLastRoundUsedCore,
                                                         double originMemoryComputeScore) const
{
    if (curBaseN % qmmv3_tiling_const::BASIC_BLOCK_SIZE_128 != 0UL &&
        inputParams_.kSize < GetShapeWithDataType(LOAD_BALANCE_BASE_N_128_ALIGN_K_THRESHOLD, inputParams_.aDtype)) {
        return true;
    }
    if (roundLimit > LOAD_BALANCE_SMALL_ROUND_LIMIT) {
        // Larger-round adjustments must retain a 128-column-aligned baseN for Fixpipe writeback.
        if (curBaseN % qmmv3_tiling_const::BASIC_BLOCK_SIZE_128 != 0UL) {
            return true;
        }
        const bool isKInnerAxisUnaligned = (!inputParams_.transA &&
                                            GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype) %
                                                    qmmv3_tiling_const::L2_ALIGN_SIZE !=
                                                0UL) ||
                                           (inputParams_.transB &&
                                            GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype) %
                                                    qmmv3_tiling_const::L2_ALIGN_SIZE !=
                                                0UL);
        // The K threshold is in elements; reject M changes only, leaving N-only candidates eligible.
        if (curBaseM != baseBlockRes_.baseM && isKInnerAxisUnaligned &&
            inputParams_.kSize < qmmv3_tiling_const::LOAD_BALANCE_THRESHOLD) {
            return true;
        }
    }
    // Keep a candidate from crossing the compute/MTE2 roofline while load-balance changes the logical block grid.
    // Use the common Cube/MX arithmetic-intensity model with the effective L2 bandwidth below.
    if (ShouldKeepOriginForRoofline(curBaseM, curBaseN)) {
        return true;
    }
    bool isOriginBase = curBaseM == baseBlockRes_.baseM && curBaseN == baseBlockRes_.baseN;
    uint64_t curLastRoundBlockCnt = GetLastRoundBlockCnt(curBaseM, curBaseN);
    double curMemoryComputeScore = GetMemoryComputeScore(curBaseM, curBaseN);
    bool lastRoundBlockCntLess = curLastRoundBlockCnt < originLastRoundUsedCore;
    bool memoryComputeWorseWithoutCoreGain = curLastRoundBlockCnt == originLastRoundUsedCore &&
                                             curMemoryComputeScore > originMemoryComputeScore + SCORE_COMPARE_EPS;
    return isOriginBase || lastRoundBlockCntLess || memoryComputeWorseWithoutCoreGain;
}

bool BaseBlockCalculator::ShouldKeepOriginForRoofline(uint64_t curBaseM, uint64_t curBaseN) const
{
    if (curBaseM == baseBlockRes_.baseM && curBaseN == baseBlockRes_.baseN) {
        return false;
    }

    // This guard targets the load-balance trade-off only: if a candidate removes a whole wave, keep it eligible even
    // when its per-tile intensity is lower.  For the same number of waves, require that it really adds logical work
    // before trading the original compute-bound tile for a memory-bound one.
    const uint64_t originBlockCnt = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, baseBlockRes_.baseM) *
                                    ops::CeilDiv(inputParams_.nSize, baseBlockRes_.baseN);
    const uint64_t candidateBlockCnt = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, curBaseM) *
                                       ops::CeilDiv(inputParams_.nSize, curBaseN);
    if (GetSingleCoreMaxRound(curBaseM, curBaseN) != GetSingleCoreMaxRound(baseBlockRes_.baseM, baseBlockRes_.baseN) ||
        candidateBlockCnt <= originBlockCnt) {
        return false;
    }

    const double originIntensity = GetTileArithmeticIntensity(baseBlockRes_.baseM, baseBlockRes_.baseN,
                                                              inputParams_.aDtype, inputParams_.bDtype);
    const double candidateIntensity = GetTileArithmeticIntensity(curBaseM, curBaseN, inputParams_.aDtype,
                                                                 inputParams_.bDtype);
    const double dtypeBytes = GetDtypeBytes(inputParams_.aDtype);
    if (dtypeBytes <= 0.0 || compileInfo_.aicNum == 0U) {
        return false;
    }

    // Match EstimateMatmulMacTimeUs: B8 peak is scaled by input element size and replicated over active AICs.
    const double macsPerCycle = static_cast<double>(qmmv3_tiling_const::B8_CUBE_MACS_PER_CYCLE) / dtypeBytes;
    const double cubeMacsPerUs = macsPerCycle * qmmv3_tiling_const::ASCEND_950_CUBE_FREQ_MHZ *
                                 static_cast<double>(compileInfo_.aicNum);
    // Use effective L2 bandwidth here to avoid over-constraining MX candidates at the early base-block stage.
    const double l2BytesPerUs = qmmv3_tiling_const::ASCEND_950_MAX_L2_BW_TBPS *
                                qmmv3_tiling_const::MTE2_BW_UTILIZATION * qmmv3_tiling_const::BYTES_PER_US_PER_TBPS;
    const double rooflineIntensity = cubeMacsPerUs / l2BytesPerUs;
    const double originComputeBoundLimit = rooflineIntensity * (1.0 + LOAD_BALANCE_ROOFLINE_MARGIN);
    const double candidateMte2BoundLimit = rooflineIntensity * (1.0 - LOAD_BALANCE_ROOFLINE_MARGIN);
    return originIntensity > originComputeBoundLimit && candidateIntensity < candidateMte2BoundLimit;
}

void BaseBlockCalculator::ApplyLoadBalanceBase(uint64_t bestBaseM, uint64_t bestBaseN)
{
    baseBlockRes_.baseM = bestBaseM;
    baseBlockRes_.baseN = bestBaseN;
    if (baseBlockRes_.baseM > inputParams_.mSize) {
        baseBlockRes_.baseM = ops::CeilAlign(inputParams_.mSize, GetBaseMAlignSize());
    }
    if (baseBlockRes_.baseN > inputParams_.nSize) {
        baseBlockRes_.baseN = ops::CeilAlign(inputParams_.nSize, GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));
    }
}

uint64_t BaseBlockCalculator::GetSingleCoreMaxRound(uint64_t baseM, uint64_t baseN) const
{
    uint64_t blockCnt = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, baseM) *
                        ops::CeilDiv(inputParams_.nSize, baseN);
    return ops::CeilDiv(blockCnt, static_cast<uint64_t>(compileInfo_.aicNum));
}

double BaseBlockCalculator::GetBalanceRate(uint64_t baseM, uint64_t baseN) const
{
    uint64_t round = GetSingleCoreMaxRound(baseM, baseN);
    return static_cast<double>(batchCoreCnt_) * inputParams_.mSize * inputParams_.nSize / compileInfo_.aicNum /
           (static_cast<double>(round) * baseM * baseN);
}

uint64_t BaseBlockCalculator::GetLastRoundBlockCnt(uint64_t baseM, uint64_t baseN) const
{
    uint64_t aicNum = static_cast<uint64_t>(compileInfo_.aicNum);
    uint64_t blockCnt = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, baseM) *
                        ops::CeilDiv(inputParams_.nSize, baseN);
    uint64_t tailBlockCnt = blockCnt % aicNum;
    return tailBlockCnt == 0UL ? aicNum : tailBlockCnt;
}

bool BaseBlockCalculator::AdjustBaseBlockDefault()
{
    uint64_t baseMAlignNum = inputParams_.transA ?
                                 GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype) :
                                 qmmv3_tiling_const::CUBE_BLOCK;
    uint64_t baseNAlignNum = GetBaseNAlignSize(qmmv3_tiling_const::L2_ALIGN_SIZE);
    uint64_t baseKAlignNum = (inputParams_.transA && !inputParams_.transB) ?
                                 GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_32, inputParams_.aDtype) :
                                 GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype);
    if (IsMxBackwardTrans()) {
        baseKAlignNum = GetShapeWithDataType(qmmv3_tiling_const::MXFP_DIVISOR_SIZE, inputParams_.aDtype);
    }
    OP_TILING_CHECK(
        baseMAlignNum == 0UL || baseNAlignNum == 0UL || baseKAlignNum == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "Invalid base block alignment: baseMAlignNum(%lu), baseNAlignNum(%lu), baseKAlignNum(%lu) should be "
            "greater than 0.",
            baseMAlignNum, baseNAlignNum, baseKAlignNum),
        return false);
    uint64_t mMaxtile = MathUtil::CeilDivision(inputParams_.mSize, baseMAlignNum);
    uint64_t nMaxtile = MathUtil::CeilDivision(inputParams_.nSize, baseNAlignNum);
    uint64_t tempBaseM = baseBlockRes_.baseM;
    uint64_t tempBaseN = baseBlockRes_.baseN;
    uint64_t coreNumMN = compileInfo_.aicNum / batchCoreCnt_;
    if (mMaxtile * nMaxtile < coreNumMN && (inputParams_.transA || !inputParams_.transB)) {
        return true;
    }

    uint64_t mCore = MathUtil::CeilDivision(inputParams_.mSize, baseBlockRes_.baseM);
    uint64_t nCore = MathUtil::CeilDivision(inputParams_.nSize, baseBlockRes_.baseN);
    if (mMaxtile < nMaxtile || (mMaxtile == nMaxtile && baseNAlignNum == qmmv3_tiling_const::CUBE_BLOCK)) {
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = coreNumMN / mCore;
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
    } else {
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
        mCore = coreNumMN / nCore;
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
    }

    while (tempBaseN >= tempBaseM * BASEM_BASEN_RATIO && nCore < coreNumMN / qmmv3_tiling_const::NUM_HALF &&
           tempBaseN != baseNAlignNum) {
        nCore = nCore * DOUBLE_CORE_NUM;
        mCore = coreNumMN / nCore;
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
    }
    while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO && mCore < coreNumMN / qmmv3_tiling_const::NUM_HALF &&
           tempBaseM != baseMAlignNum) {
        mCore = mCore * DOUBLE_CORE_NUM;
        nCore = coreNumMN / mCore;
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlignNum);
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlignNum);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
    }
    TrySwapBaseMNForMxFalseTrue(tempBaseM, tempBaseN);
    uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, baseKAlignNum);
    uint64_t kValueMax = GetShapeWithDataType(compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM,
                                              inputParams_.aDtype) /
                         std::max(tempBaseM, tempBaseN);
    if (kValueMax >= baseKAlignNum) {
        baseBlockRes_.baseM = tempBaseM;
        baseBlockRes_.baseN = tempBaseN;
        kValueMax = ops::FloorAlign(kValueMax, baseKAlignNum);
        baseBlockRes_.baseK = std::min(kValueAlign, kValueMax);
        baseBlockRes_.baseK = baseBlockRes_.baseK > BASEK_LIMIT ?
                                  ops::CeilAlign(baseBlockRes_.baseK / qmmv3_tiling_const::NUM_HALF, baseKAlignNum) :
                                  baseBlockRes_.baseK;
        baseBlockRes_.useTailWinLogic = false;
    }
    return true;
}

void BaseBlockCalculator::TrySwapBaseMNForMxFalseTrue(uint64_t& baseM, uint64_t& baseN) const
{
    // MX false/true can end up with a narrow unaligned N tile. In single-round cases, try swapping M/N so baseN
    // becomes 128-aligned without reducing core utilization.
    if (!inputParams_.isMxPerGroup || inputParams_.transA || !inputParams_.transB ||
        baseN % qmmv3_tiling_const::BASIC_BLOCK_SIZE_128 == 0UL) {
        return;
    }
    uint64_t swapBaseM = baseN;
    uint64_t swapBaseN = baseM;
    uint64_t swapRound = GetSingleCoreMaxRound(swapBaseM, swapBaseN);
    // Only adjust single-round cases here; multi-round shapes are handled by load-balance search.
    if (swapRound != 1UL) {
        return;
    }
    uint64_t curMCore = MathUtil::CeilDivision(inputParams_.mSize, baseM);
    uint64_t curNCore = MathUtil::CeilDivision(inputParams_.nSize, baseN);
    uint64_t swapMCore = MathUtil::CeilDivision(inputParams_.mSize, swapBaseM);
    uint64_t swapNCore = MathUtil::CeilDivision(inputParams_.nSize, swapBaseN);
    uint64_t curUsedCore = curMCore * curNCore;
    uint64_t swapUsedCore = swapMCore * swapNCore;
    double curCoreShapeScore = GetBaseShapeScore(curMCore, curNCore);
    double swapCoreShapeScore = GetBaseShapeScore(swapMCore, swapNCore);
    bool swapCoreShapeBetter = swapCoreShapeScore + SCORE_COMPARE_EPS < curCoreShapeScore;
    bool swapBaseNIsFriendly = IsScoreEqual(swapCoreShapeScore, curCoreShapeScore) &&
                               swapBaseN % qmmv3_tiling_const::BASIC_BLOCK_SIZE_128 == 0UL;
    if (swapUsedCore >= curUsedCore && (swapCoreShapeBetter || swapBaseNIsFriendly)) {
        baseM = swapBaseM;
        baseN = swapBaseN;
        baseN = ops::CeilAlign(baseN, GetBaseNAlignSize(qmmv3_tiling_const::L2_ALIGN_SIZE));
    }
}

bool BaseBlockCalculator::AdjustBaseBlockPerblock()
{
    uint64_t coreNumMN = compileInfo_.aicNum / batchCoreCnt_;
    if (inputParams_.groupSizeM == 1UL) {
        return AdjustBaseBlockPertile(coreNumMN);
    } else if (baseBlockRes_.baseM == PER_BLOCK_BASE_SIZE_256 &&
               ops::CeilDiv(inputParams_.mSize, qmmv3_tiling_const::PER_BLOCK_SIZE) *
                       ops::CeilDiv(inputParams_.nSize, baseBlockRes_.baseN) <=
                   coreNumMN) {
        baseBlockRes_.baseM = qmmv3_tiling_const::PER_BLOCK_SIZE;
    } else if (baseBlockRes_.baseN == PER_BLOCK_BASE_SIZE_256 &&
               ops::CeilDiv(inputParams_.mSize, baseBlockRes_.baseM) *
                       ops::CeilDiv(inputParams_.nSize, qmmv3_tiling_const::PER_BLOCK_SIZE) <=
                   coreNumMN) {
        baseBlockRes_.baseN = qmmv3_tiling_const::PER_BLOCK_SIZE;
    }
    return true;
}

bool BaseBlockCalculator::AdjustBaseBlockPertile(uint64_t coreNumMN)
{
    uint64_t baseMAlignNum = inputParams_.transA ?
                                 GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype) :
                                 qmmv3_tiling_const::CUBE_BLOCK;
    uint64_t baseNAlignNum = GetBaseNAlignSize(qmmv3_tiling_const::L2_ALIGN_SIZE);
    uint64_t adjustBaseM = baseBlockRes_.baseM;
    uint64_t adjustBaseN = baseBlockRes_.baseN;
    uint64_t adjustMCore = MathUtil::CeilDivision(inputParams_.mSize, adjustBaseM);
    uint64_t adjustNCore = MathUtil::CeilDivision(inputParams_.nSize, adjustBaseN);

    adjustMCore = coreNumMN / adjustNCore;
    adjustBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, adjustMCore), baseMAlignNum);
    adjustMCore = MathUtil::CeilDivision(inputParams_.mSize, adjustBaseM);

    while (adjustBaseN / qmmv3_tiling_const::NUM_HALF >= baseNAlignNum &&
           adjustMCore * MathUtil::CeilDivision(inputParams_.nSize, adjustBaseN / qmmv3_tiling_const::NUM_HALF) <=
               coreNumMN) {
        adjustBaseN = adjustBaseN / qmmv3_tiling_const::NUM_HALF;
        adjustNCore = MathUtil::CeilDivision(inputParams_.nSize, adjustBaseN);
    }

    while (adjustBaseN > adjustBaseM * BASEM_BASEN_RATIO &&
           adjustBaseN / qmmv3_tiling_const::NUM_HALF >= baseNAlignNum) {
        uint64_t tempBaseN = adjustBaseN / qmmv3_tiling_const::NUM_HALF;
        uint64_t tempNCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
        if (tempNCore == 0UL || tempNCore > coreNumMN) {
            break;
        }
        uint64_t tempMCore = coreNumMN / tempNCore;
        uint64_t tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, tempMCore), baseMAlignNum);
        tempMCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        uint64_t tempUsedCoreNum = tempMCore * tempNCore;

        if (tempUsedCoreNum > coreNumMN) {
            break;
        }
        adjustBaseM = tempBaseM;
        adjustBaseN = tempBaseN;
        adjustMCore = tempMCore;
        adjustNCore = tempNCore;
    }
    if (adjustBaseM <= PER_BLOCK_BASE_SIZE_256 && adjustBaseN <= PER_BLOCK_BASE_SIZE_256) {
        baseBlockRes_.baseM = adjustBaseM;
        baseBlockRes_.baseN = adjustBaseN;
    }
    return true;
}

bool BaseBlockCalculator::AdjustBaseBlockMmadS8S4(uint64_t oriBlock)
{
    uint64_t baseMAlignNum = inputParams_.transA ?
                                 GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype) :
                                 qmmv3_tiling_const::CUBE_BLOCK;
    uint64_t baseNAlignNum = qmmv3_tiling_const::L2_ALIGN_SIZE;
    uint64_t baseKAlignNum = (inputParams_.transA && !inputParams_.transB) ?
                                 GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_32, inputParams_.aDtype) :
                                 GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype);
    baseKAlignNum = std::min(baseKAlignNum, inputParams_.kSize);
    OP_TILING_CHECK(
        baseMAlignNum == 0UL || baseNAlignNum == 0UL || baseKAlignNum == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "Invalid MMAD S8S4 alignment: baseMAlignNum(%lu), baseNAlignNum(%lu), baseKAlignNum(%lu) should be "
            "greater than 0.",
            baseMAlignNum, baseNAlignNum, baseKAlignNum),
        return false);
    uint64_t mMaxtile = MathUtil::CeilDivision(inputParams_.mSize, baseMAlignNum);
    uint64_t nMaxtile = MathUtil::CeilDivision(inputParams_.nSize, baseNAlignNum);
    uint64_t tempBaseM = baseMAlignNum;
    uint64_t tempBaseN = baseNAlignNum;
    uint64_t coreNumMN = static_cast<uint64_t>(compileInfo_.aicNum) / batchCoreCnt_;
    bool optimalFound = false;
    if (mMaxtile * nMaxtile < (oriBlock / batchCoreCnt_) && mMaxtile != 1UL && nMaxtile != 1UL) {
        return true;
    }
    if (mMaxtile == 1UL || nMaxtile == 1UL) {
        tempBaseM = mMaxtile == 1UL ?
                        baseMAlignNum :
                        std::max(baseMAlignNum,
                                 ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, coreNumMN), baseMAlignNum));
        tempBaseN = nMaxtile == 1UL ?
                        baseNAlignNum :
                        std::max(baseNAlignNum,
                                 ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, coreNumMN), baseNAlignNum));
        optimalFound = true;
    } else {
        optimalFound = CalculateOptimalSplit(tempBaseM, tempBaseN, baseMAlignNum, baseNAlignNum, baseKAlignNum);
    }
    uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, baseKAlignNum);
    uint64_t kValueMax = GetShapeWithDataType(compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM,
                                              inputParams_.aDtype) /
                         std::max(tempBaseM, tempBaseN);
    if (kValueMax >= baseKAlignNum && optimalFound) {
        baseBlockRes_.baseM = tempBaseM;
        baseBlockRes_.baseN = tempBaseN;
        kValueMax = ops::FloorAlign(kValueMax, baseKAlignNum);
        baseBlockRes_.baseK = std::min(kValueAlign, kValueMax);
        baseBlockRes_.baseK = baseBlockRes_.baseK > BASEK_LIMIT ? baseBlockRes_.baseK / qmmv3_tiling_const::NUM_HALF :
                                                                  baseBlockRes_.baseK;
        uint64_t maxAlignSize = std::max(
            GetShapeWithDataType(qmmv3_tiling_const::CUBE_REDUCE_BLOCK, inputParams_.aDtype),
            GetShapeWithDataType(qmmv3_tiling_const::CUBE_REDUCE_BLOCK, inputParams_.bDtype));
        OP_TILING_CHECK(maxAlignSize == 0UL,
                        CUBE_INNER_ERR_REPORT(
                            inputParams_.opName,
                            "Invalid MMAD S8S4 K alignment: maxAlignSize(%lu) should be greater than 0.", maxAlignSize),
                        return false);
        baseBlockRes_.baseK = ops::CeilAlign(baseBlockRes_.baseK, maxAlignSize);
        baseBlockRes_.useTailWinLogic = false;
    }
    return true;
}

bool BaseBlockCalculator::CalculateOptimalSplit(uint64_t& baseM, uint64_t& baseN, uint64_t baseMAlignNum,
                                                uint64_t baseNAlignNum, uint64_t baseKAlignNum) const
{
    uint64_t mMaxtile = MathUtil::CeilDivision(inputParams_.mSize, baseMAlignNum);
    uint64_t nMaxtile = MathUtil::CeilDivision(inputParams_.nSize, baseNAlignNum);
    uint64_t maxUsedCore = MathUtil::CeilDivision(inputParams_.mSize, baseBlockRes_.baseM) *
                           MathUtil::CeilDivision(inputParams_.nSize, baseBlockRes_.baseN);
    uint64_t maxDiff = UINT64_MAX;
    uint64_t iterMSplite = std::min(mMaxtile, static_cast<uint64_t>(compileInfo_.aicNum / batchCoreCnt_));
    uint64_t iterNSplite = std::min(nMaxtile, static_cast<uint64_t>(compileInfo_.aicNum / batchCoreCnt_));
    uint64_t l0aHalfShape = GetShapeWithDataType(compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM,
                                                 inputParams_.aDtype);
    bool optimalFound = false;
    for (uint64_t mFactor = 1UL; mFactor <= iterMSplite; ++mFactor) {
        for (uint64_t nFactor = 1UL; nFactor <= iterNSplite; ++nFactor) {
            uint64_t tempMBase = mFactor * baseMAlignNum;
            uint64_t mCore = MathUtil::CeilDivision(inputParams_.mSize, tempMBase);
            uint64_t tempNBase = nFactor * baseNAlignNum;
            uint64_t nCore = MathUtil::CeilDivision(inputParams_.nSize, tempNBase);
            uint64_t usedCore = mCore * nCore;
            uint64_t diff = (tempMBase >= tempNBase) ? tempMBase - tempNBase : tempNBase - tempMBase;
            uint64_t kValueMax = l0aHalfShape / std::max(tempMBase, tempNBase);
            if (usedCore > compileInfo_.aicNum / batchCoreCnt_) {
                continue;
            }
            if ((usedCore > maxUsedCore || (usedCore == maxUsedCore && diff < maxDiff)) && kValueMax >= baseKAlignNum) {
                maxUsedCore = usedCore;
                maxDiff = diff;
                baseM = tempMBase;
                baseN = tempNBase;
                optimalFound = true;
            }
        }
    }
    return optimalFound;
}

bool BaseBlockCalculator::IsMxBackwardTrans() const
{
    return inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 && (inputParams_.transA || !inputParams_.transB);
}

// ---- DAV_9201(960DT) load-balance base-block search（移植自 ops-nn-dev，SocVersion 版改为 NpuArch 版）----

bool BaseBlockCalculator::IsMxKOdd() const
{
    return inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 &&
           ops::CeilDiv(inputParams_.kSize, qmmv3_tiling_const::MX_GROUP_SIZE) %
                   qmmv3_tiling_const::MXFP_MULTI_BASE_SIZE !=
               0;
}

uint32_t BaseBlockCalculator::CalShortWinLen() const
{
    float sqrtNum = std::sqrt(compileInfo_.aicNum * 1.0f);
    for (uint32_t i = static_cast<uint32_t>(std::floor(sqrtNum)); i >= 1; i--) {
        if (compileInfo_.aicNum % i == 0) {
            return i;
        }
    }
    return 1U;
}

bool BaseBlockCalculator::IsDoubleEqual(double a, double b) const
{
    double diff = a - b;
    return diff > -LB_DOUBLE_EQUAL_EPS && diff < LB_DOUBLE_EQUAL_EPS;
}

bool BaseBlockCalculator::IsBaseK64Aligned(ge::DataType dtype) const
{
    if (inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 || dtype == ge::DT_INT4 || dtype == ge::DT_HIFLOAT4) {
        return true;
    }
    return false;
}

BaseBlockRes BaseBlockCalculator::ComputeBaseBlockPlain()
{
    BaseBlockRes curBaseBlock;
    // baseM/baseN/baseK对齐原则与3510一致：L1内轴32B/外轴16对齐，L0上baseM/baseN 16对齐、baseK 32B对齐。
    // baseM/baseN 能取的最大值：一个固定为256，另一个由l0c size确定（l0c为512KB时最大512）。
    uint64_t baseMax = ops::FloorDiv(compileInfo_.l0cSize,
                                     qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 * qmmv3_tiling_const::DATA_SIZE_L0C);

    curBaseBlock.baseM =
        std::min(inputParams_.mSize,
                 inputParams_.mSize > inputParams_.nSize ? baseMax : qmmv3_tiling_const::BASIC_BLOCK_SIZE_256);
    curBaseBlock.baseM = ops::CeilAlign(curBaseBlock.baseM, GetBaseMAlignSize());

    curBaseBlock.baseN =
        std::min(inputParams_.nSize,
                 inputParams_.mSize < inputParams_.nSize ? baseMax : qmmv3_tiling_const::BASIC_BLOCK_SIZE_256);
    curBaseBlock.baseN = ops::CeilAlign(curBaseBlock.baseN, GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));

    uint64_t baseKDefaultSize =
        GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_128, inputParams_.aDtype);
    curBaseBlock.baseK = ops::CeilAlign(std::min(baseKDefaultSize, inputParams_.kSize), GetBaseKAlignSize());

    if (!(inputParams_.transA && !inputParams_.transB) && compileInfo_.l0cSize == LB_SPLITMN_LOC_SIZE) {
        // l0c为512KB时baseM/baseN最大可达512，需按L0A/L0B(半容量)收半，保证baseK仍有空间。
        if (GetSizeWithDataType(curBaseBlock.baseM * curBaseBlock.baseK, inputParams_.aDtype) >
            compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM) {
            curBaseBlock.baseM = curBaseBlock.baseM / qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
        }
        if (GetSizeWithDataType(curBaseBlock.baseN * curBaseBlock.baseK, inputParams_.bDtype) >
            compileInfo_.l0bSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM) {
            curBaseBlock.baseN = curBaseBlock.baseN / qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
        }
    }

    return curBaseBlock;
}

bool BaseBlockCalculator::RearrangeBasicBlock(const BaseBlockRes& baseBlockInit)
{
    baseBlockRes_ = baseBlockInit;
    // 是否按小shape逻辑调整（块数少于核数时做小shape调整）
    uint64_t oriBlock = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, baseBlockInit.baseM) *
                        ops::CeilDiv(inputParams_.nSize, baseBlockInit.baseN);
    if (oriBlock >= static_cast<uint64_t>(compileInfo_.aicNum)) {
        return true;
    }
    if (inputParams_.isPertoken) {
        // 对齐 dev AdjustBasicBlock91096：9201上pertoken由单AIV产出，不做小shape调整。
        return true;
    }
    return AdjustBaseBlockDefault();
}

double BaseBlockCalculator::CalBalanceRate(uint64_t baseM, uint64_t baseN) const
{
    uint64_t singleCoreMaxRound =
        ops::CeilDiv(ops::CeilDiv(inputParams_.mSize, baseM) * ops::CeilDiv(inputParams_.nSize, baseN),
                     static_cast<uint64_t>(compileInfo_.aicNum));
    return static_cast<double>(inputParams_.mSize) * inputParams_.nSize / compileInfo_.aicNum /
           (singleCoreMaxRound * baseM * baseN);
}

bool BaseBlockCalculator::IsBalanceAFullLoad(uint64_t baseM, uint64_t baseN) const
{
    if (inputParams_.batchA != 1UL || IsMxKOdd() || IsMxBackwardTrans()) {
        return false;
    }
    uint64_t singleCoreASize = GetSizeWithDataType(baseM * inputParams_.kSize, inputParams_.aDtype);
    uint32_t winShortEdge = CalShortWinLen();
    uint64_t mBlockCnt = ops::CeilDiv(inputParams_.mSize, baseM);
    uint64_t nBlockCnt = ops::CeilDiv(inputParams_.nSize, baseN);
    // mcnt为1/2/4...且为核数因数时，ASW可保证所有核上的计算对M的依赖不换行，可做A全载。
    return singleCoreASize <= compileInfo_.l1Size / LB_AFULLLOAD_SINGLE_CORE_A_SCALER && mBlockCnt <= nBlockCnt &&
           (mBlockCnt * nBlockCnt <= static_cast<uint64_t>(compileInfo_.aicNum) ||
            (mBlockCnt <= winShortEdge && compileInfo_.aicNum % mBlockCnt == 0));
}

uint64_t BaseBlockCalculator::CalMaxBasicBlockLimited(uint64_t shapeSize, uint64_t alignUnit, uint64_t l0BufferSize,
                                                      bool isSplite) const
{
    // L0A/L0B容量限制：至少给baseK留128元素
    constexpr uint64_t minKL0 = 128UL;
    uint64_t maxBaseMNWithL0C = compileInfo_.l0cSize / qmmv3_tiling_const::DATA_SIZE_L0C / qmmv3_tiling_const::CUBE_BLOCK;
    uint64_t maxBaseBlock = std::min(l0BufferSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / minKL0, maxBaseMNWithL0C);

    // K内轴限制：K轴内轴需256Byte对齐（非转置A或转置B时K为内轴）
    uint64_t maxBaseMNWithKInner = compileInfo_.l1Size / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
                                   qmmv3_tiling_const::DOUBLE_BUFFER_NUM / qmmv3_tiling_const::BASIC_BLOCK_SIZE_256;
    if (!inputParams_.transA || inputParams_.transB) {
        maxBaseBlock = std::min(maxBaseBlock, maxBaseMNWithKInner);
    }

    if (isSplite && compileInfo_.l0cSize == LB_SPLITMN_LOC_SIZE) {
        maxBaseBlock = std::min(l0BufferSize / minKL0, maxBaseMNWithL0C);
    }

    // 由输入Shape限制更新
    maxBaseBlock = std::min(ops::CeilAlign(shapeSize, qmmv3_tiling_const::CUBE_BLOCK),
                            ops::FloorAlign(maxBaseBlock, alignUnit));
    return maxBaseBlock;
}

void BaseBlockCalculator::GetBaseK(BaseBlockRes& baseBlockTemp)
{
    uint64_t baseMax = std::max(baseBlockTemp.baseM, baseBlockTemp.baseN);
    uint64_t baseMin = std::min(baseBlockTemp.baseM, baseBlockTemp.baseN);

    uint64_t baseKAlignNum =
        inputParams_.isMxPerGroup ?
            qmmv3_tiling_const::MXFP_DIVISOR_SIZE :
            GetShapeWithDataType(qmmv3_tiling_const::CUBE_REDUCE_BLOCK, inputParams_.aDtype);
    uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, baseKAlignNum);
    uint64_t maxBaseK = GetShapeWithDataType(
        compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / baseMax, inputParams_.aDtype);

    if (baseMax > qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 && compileInfo_.l0cSize == LB_SPLITMN_LOC_SIZE) {
        // l0c为512KB且baseMN较大时，按L0A切半后的最大边重算baseK上限。
        constexpr uint64_t maxSplitNmNum = 2UL;
        uint64_t maxSplitedBase =
            ops::CeilDiv(ops::CeilDiv(baseMax, qmmv3_tiling_const::CUBE_BLOCK), maxSplitNmNum) *
            qmmv3_tiling_const::CUBE_BLOCK;
        maxBaseK = GetShapeWithDataType(
            compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / std::max(maxSplitedBase, baseMin),
            inputParams_.aDtype);
    }

    if (kValueAlign <= maxBaseK) {
        kValueAlign = kValueAlign > BASEK_LIMIT ? kValueAlign / qmmv3_tiling_const::NUM_HALF : kValueAlign;
        baseBlockTemp.baseK = ops::CeilAlign(kValueAlign, baseKAlignNum);
        return;
    }

    if (inputParams_.transA && !inputParams_.transB) {
        maxBaseK = maxBaseK > BASEK_LIMIT ? maxBaseK / qmmv3_tiling_const::NUM_HALF : maxBaseK;
        baseBlockTemp.baseK = ops::FloorAlign(maxBaseK, baseKAlignNum);
        return;
    }

    if (GetSizeWithDataType(maxBaseK, inputParams_.aDtype) >= qmmv3_tiling_const::BASIC_BLOCK_SIZE_256) {
        baseBlockTemp.baseK = ops::FloorAlign(
            maxBaseK, GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_256, inputParams_.aDtype));
        baseBlockTemp.baseK =
            baseBlockTemp.baseK > BASEK_LIMIT ? baseBlockTemp.baseK / qmmv3_tiling_const::NUM_HALF :
                                                baseBlockTemp.baseK;
        return;
    }

    for (uint64_t baseK : LB_BASE_K_CANDIDATE) {
        if (maxBaseK >= baseK) {
            OP_TILING_CHECK(baseK == 32UL && IsBaseK64Aligned(inputParams_.aDtype),
                            CUBE_INNER_ERR_REPORT(
                                inputParams_.opName,
                                "When BaseK is 32, dtype of x must not be MXFP8, FLOAT4, INT4 or HIFLOAT4, actual "
                                "BaseK is %lu, dtype of x is %s",
                                baseK, ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str()),
                            return);
            baseBlockTemp.baseK = baseK;
            return;
        }
    }
}

bool BaseBlockCalculator::GetSocSpecAdjustBalanceInfo(SocSpecifyParams& outInfo) const
{
    if (platformInfo_ == nullptr) {
        return false;
    }
    std::string coreCntStr = std::to_string(LB_DEFAULT_CORE_CNT);
    std::string ddrRateStr = std::to_string(LB_DEFAULT_DDR_RATE);
    std::string l2RateStr = std::to_string(LB_DEFAULT_L2_RATE);
    std::string freqStr = std::to_string(LB_DEFAULT_FREQ_MHZ);

    (void)platformInfo_->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    (void)platformInfo_->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    (void)platformInfo_->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    (void)platformInfo_->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);

    outInfo.freq = static_cast<double>(LbStrToIntWithDefault(freqStr, LB_DEFAULT_FREQ_MHZ)) /
                   static_cast<double>(GHZ_TO_MHZ);
    int64_t coreCnt = LbStrToIntWithDefault(coreCntStr, LB_DEFAULT_CORE_CNT);
    int64_t ddrRate = LbStrToIntWithDefault(ddrRateStr, LB_DEFAULT_DDR_RATE);
    int64_t l2Rate = LbStrToIntWithDefault(l2RateStr, LB_DEFAULT_L2_RATE);
    outInfo.hbmBw = outInfo.freq * static_cast<double>(coreCnt) * static_cast<double>(ddrRate) / LB_KB_SIZE;
    outInfo.l2Bw = outInfo.freq * static_cast<double>(coreCnt) * static_cast<double>(l2Rate) / LB_KB_SIZE;
    outInfo.CalSingleCoreComputePower();
    return true;
}

bool BaseBlockCalculator::ComputeBaseBlockLoadBalance()
{
    if (compileInfo_.npuArch != NpuArch::DAV_9201) {
        OP_LOGE(inputParams_.opName, "ComputeBaseBlockLoadBalance isn't supported on this platform.");
        return false;
    }

    BaseBlockRes baseBlockInit = ComputeBaseBlockPlain();
    if (inputParams_.isPertoken && baseBlockInit.baseM * baseBlockInit.baseN > LB_BASIC_BLOCK_LIMIT_ONE_VECTOR) {
        // 9201上pertoken结果由单AIV一次产出，限制baseM*baseN面积（128*256）。
        baseBlockInit.baseM = LB_MAX_BASEM_ONE_VECTOR;
    }
    if (!RearrangeBasicBlock(baseBlockInit)) {
        return false;
    }
    baseBlockInit = baseBlockRes_;

    bool curIsAFullLoad = IsBalanceAFullLoad(baseBlockInit.baseM, baseBlockInit.baseN);
    uint64_t curM = baseBlockInit.baseM;
    uint64_t curN = baseBlockInit.baseN;
    uint64_t curTotalBlockCnt = ops::CeilDiv(inputParams_.mSize, curM) * ops::CeilDiv(inputParams_.nSize, curN);
    // 计算达10轮及以上，避免局部最优，用默认基本块。
    if (ops::CeilDiv(curTotalBlockCnt, static_cast<uint64_t>(compileInfo_.aicNum)) >= 10UL) {
        baseBlockRes_ = baseBlockInit;
        return true;
    }
    uint64_t baseMAlign = GetBaseMAlignSize();
    uint64_t baseNAlign = GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE);
    bool mIsSplite = inputParams_.mSize >= inputParams_.nSize && inputParams_.isMxPerGroup;
    bool nIsSplite = inputParams_.mSize < inputParams_.nSize && inputParams_.isMxPerGroup;

    uint64_t maxBaseM = CalMaxBasicBlockLimited(inputParams_.mSize, baseMAlign, compileInfo_.l0aSize, mIsSplite);
    uint64_t maxBaseN = CalMaxBasicBlockLimited(inputParams_.nSize, baseNAlign, compileInfo_.l0bSize, nIsSplite);

    OP_TILING_CHECK(maxBaseM == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The computed maxBaseM is zero."), return false);
    OP_TILING_CHECK(maxBaseN == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The computed maxBaseN is zero."), return false);

    SocSpecifyParams socSpecAdjustBalanceInfo;
    if (!GetSocSpecAdjustBalanceInfo(socSpecAdjustBalanceInfo)) {
        // 平台规格不可得时退回初始基块，保持功能可用。
        OP_LOGE(inputParams_.opName, "SocSpecAdjustBalanceInfo is not found on this platform.");
        baseBlockRes_ = baseBlockInit;
        return true;
    }

    double cmRange =
        (static_cast<double>(inputParams_.mSize) + inputParams_.nSize) /
        (static_cast<double>(inputParams_.mSize) * inputParams_.nSize);
    double computePower = socSpecAdjustBalanceInfo.singleCoreComputePower * compileInfo_.aicNum;

    double cubeBoundEdge = (socSpecAdjustBalanceInfo.l2Bw / computePower) +
                           (1 - socSpecAdjustBalanceInfo.l2Bw / socSpecAdjustBalanceInfo.hbmBw) * cmRange;
    // 考虑scale的影响
    double cubeBoundParam = (static_cast<double>(curM) + curN) / (static_cast<double>(curM) * curN);
    double balanceRate = CalBalanceRate(curM, curN);
    for (uint64_t curBaseM = maxBaseM; curBaseM >= 1 && curBaseM <= maxBaseM; curBaseM -= baseMAlign) {
        uint64_t curMaxBaseN = std::min(maxBaseN, ops::FloorAlign(compileInfo_.l0cSize /
                                                                      qmmv3_tiling_const::DATA_SIZE_L0C / curBaseM,
                                                                  baseNAlign));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN >= 1 && curBaseN <= curMaxBaseN; curBaseN -= baseNAlign) {
            double curCubeBoundParam =
                (static_cast<double>(curBaseM) + curBaseN) / (static_cast<double>(curBaseM) * curBaseN);
            double curBalanceRate = CalBalanceRate(curBaseM, curBaseN);
            bool cubeBoundCond = curCubeBoundParam <= cubeBoundEdge && curBalanceRate > balanceRate;
            bool balanceCond = ((curCubeBoundParam / curBalanceRate) < (cubeBoundParam / balanceRate)) ||
                               (IsDoubleEqual(curCubeBoundParam / curBalanceRate, cubeBoundParam / balanceRate) &&
                                curBalanceRate > balanceRate);
            if (cubeBoundCond || balanceCond) {
                baseBlockInit.baseM = ops::CeilAlign(curBaseM, baseMAlign);
                baseBlockInit.baseN = ops::CeilAlign(curBaseN, baseNAlign);
                cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
            }
        }
    }

    if (curIsAFullLoad && !IsBalanceAFullLoad(baseBlockInit.baseM, baseBlockInit.baseN)) {
        // 均衡搜索不得破坏A全载形态。
        baseBlockInit.baseM = curM;
        baseBlockInit.baseN = curN;
    }
    GetBaseK(baseBlockInit);
    baseBlockRes_ = baseBlockInit;
    return ValidateBaseBlock();
}

} // namespace optiling

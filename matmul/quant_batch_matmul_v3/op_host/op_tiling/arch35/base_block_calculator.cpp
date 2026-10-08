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
#include <exception>
#include <string>
#include "error_util.h"
#include "platform/platform_infos_def.h"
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

constexpr uint64_t A6_BASIC_BLOCK_LIMIT_ONE_VECTOR = 32768UL;
constexpr uint64_t A6_MAX_BASEM_ONE_VECTOR = 128UL;
constexpr uint64_t A6_SPLIT_MN_L0C_SIZE = 512UL * 1024UL;
constexpr uint64_t A6_MAX_SPLIT_MN_NUM = 2UL;
constexpr uint64_t A6_MIN_KL0 = 128UL;
constexpr uint64_t A6_BASEK_LIMIT = 4095UL;
constexpr uint64_t A6_AFULLLOAD_SINGLE_CORE_A_SCALER = 2UL;
constexpr uint64_t A6_COMPUTE_POWER_DOUBLE = 2UL;
constexpr uint64_t A6_DEFAULT_FREQ_MHZ = 1650UL;
constexpr uint64_t A6_DEFAULT_DDR_RATE = 31UL;
constexpr uint64_t A6_DEFAULT_L2_RATE = 100UL;
constexpr uint64_t A6_DEFAULT_CORE_CNT = 32UL;
constexpr uint64_t A6_KB_SIZE = 1024UL;
constexpr uint64_t A6_GHZ_TO_MHZ = 1000UL;
constexpr double A6_DOUBLE_EQUAL_EPS = 0.00001;

struct A6SocSpecifyParams {
    double hbmBw = 0.0;
    double l2Bw = 0.0;
    double freq = 0.0;
    double singleCoreComputePower = 0.0;
    uint64_t mmaFracM = 16UL;
    uint64_t mmaFracN = 16UL;
    uint64_t mmaFracK = 32UL;

    void CalSingleCoreComputePower()
    {
        singleCoreComputePower = static_cast<double>(mmaFracM * mmaFracN * mmaFracK) * freq / A6_KB_SIZE;
    }
};

int64_t StrToIntWithDefault(const std::string& str, int64_t defaultValue)
{
    if (str.empty()) {
        return defaultValue;
    }
    try {
        size_t pos = 0U;
        long long parsed = std::stoll(str, &pos, 10);
        return pos == str.size() && parsed > 0 ? static_cast<int64_t>(parsed) : defaultValue;
    } catch (const std::exception&) {
        return defaultValue;
    }
}

bool IsA6DoubleEqual(double lhs, double rhs)
{
    const double diff = lhs - rhs;
    return diff > -A6_DOUBLE_EQUAL_EPS && diff < A6_DOUBLE_EQUAL_EPS;
}

uint64_t GetNextLoadBalanceBase(uint64_t curBase, uint64_t baseAlign)
{
    if (curBase <= baseAlign) {
        return 0UL;
    }
    return curBase - baseAlign;
}

bool IsScoreEqual(double lhs, double rhs) { return lhs + SCORE_COMPARE_EPS >= rhs && rhs + SCORE_COMPARE_EPS >= lhs; }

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
                                         const QuantBatchMatmulV3CompileInfo& compileInfo, uint64_t batchCoreCnt)
    : inputParams_(inputParams), compileInfo_(compileInfo), batchCoreCnt_(batchCoreCnt)
{}

BaseBlockCalculator::BaseBlockCalculator(const QuantBatchMatmulInfo& inputParams,
                                         const QuantBatchMatmulV3CompileInfo& compileInfo,
                                         fe::PlatFormInfos* platformInfo, uint64_t batchCoreCnt)
    : inputParams_(inputParams), compileInfo_(compileInfo), batchCoreCnt_(batchCoreCnt), platformInfo_(platformInfo)
{}

bool BaseBlockCalculator::Compute(BaseBlockMode mode)
{
    baseBlockRes_ = BaseBlockRes();
    if (!ValidateInput()) {
        return false;
    }
    if (mode == BaseBlockMode::LOAD_BALANCE_960) {
        return ComputeBaseBlockLoadBalance960();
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
        case BaseBlockMode::DEFAULT:
        default:
            ComputeBaseBlockDefault();
            break;
    }
    // StreamK base block is bound to split-K scheduling. ASWT base optimization can change baseM/baseN without
    // recomputing streamKCnt and singleCoreK, so skip those adjustments and use the common validation below.
    if (mode != BaseBlockMode::STREAMK) {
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

BaseBlockRes BaseBlockCalculator::ComputeBaseBlockPlain960() const
{
    BaseBlockRes baseBlock;
    const uint64_t baseMax = compileInfo_.l0cSize /
                             (qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 * qmmv3_tiling_const::DATA_SIZE_L0C);
    baseBlock.baseM = std::min(
        inputParams_.mSize,
        inputParams_.mSize > inputParams_.nSize ? baseMax : qmmv3_tiling_const::BASIC_BLOCK_SIZE_256);
    baseBlock.baseM = ops::CeilAlign(baseBlock.baseM, GetBaseMAlignSize());
    baseBlock.baseN = std::min(
        inputParams_.nSize,
        inputParams_.mSize > inputParams_.nSize ? qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 : baseMax);
    baseBlock.baseN = ops::CeilAlign(baseBlock.baseN,
                                     GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));

    const uint64_t baseKDefaultSize =
        GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_128, inputParams_.aDtype);
    baseBlock.baseK = ops::CeilAlign(std::min(baseKDefaultSize, inputParams_.kSize), GetBaseKAlignSize());

    if (!(inputParams_.transA && !inputParams_.transB) && compileInfo_.l0cSize == A6_SPLIT_MN_L0C_SIZE) {
        if (GetSizeWithDataType(baseBlock.baseM * baseBlock.baseK, inputParams_.aDtype) >
            compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM) {
            baseBlock.baseM /= qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
        }
        if (GetSizeWithDataType(baseBlock.baseN * baseBlock.baseK, inputParams_.bDtype) >
            compileInfo_.l0bSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM) {
            baseBlock.baseN /= qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
        }
    }
    return baseBlock;
}

bool BaseBlockCalculator::AdjustSmallShapeBaseBlock960(BaseBlockRes& baseBlock) const
{
    if (inputParams_.isPertoken) {
        return false;
    }
    const uint64_t baseMAlign = inputParams_.transA ?
                                    GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype) :
                                    qmmv3_tiling_const::CUBE_BLOCK;
    const uint64_t baseNAlign = inputParams_.transB ?
                                    qmmv3_tiling_const::CUBE_BLOCK :
                                    GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype);
    uint64_t baseKAlign = (!inputParams_.transA || inputParams_.transB) ?
                              GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype) :
                              GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_32, inputParams_.aDtype);
    if (inputParams_.isMxPerGroup) {
        baseKAlign = (inputParams_.transA && !inputParams_.transB) ?
                         GetShapeWithDataType(qmmv3_tiling_const::MXFP_DIVISOR_SIZE, inputParams_.aDtype) :
                         baseKAlign;
    }
    if (baseMAlign == 0UL || baseNAlign == 0UL || baseKAlign == 0UL || batchCoreCnt_ == 0UL) {
        return false;
    }

    const uint64_t coreNumMN = static_cast<uint64_t>(compileInfo_.aicNum) / batchCoreCnt_;
    if (coreNumMN == 0UL) {
        return false;
    }
    const uint64_t mMaxTile = MathUtil::CeilDivision(inputParams_.mSize, baseMAlign);
    const uint64_t nMaxTile = MathUtil::CeilDivision(inputParams_.nSize, baseNAlign);
    if (mMaxTile * nMaxTile < coreNumMN && (inputParams_.transA || !inputParams_.transB)) {
        return false;
    }

    uint64_t tempBaseM = baseBlock.baseM;
    uint64_t tempBaseN = baseBlock.baseN;
    uint64_t mCore = MathUtil::CeilDivision(inputParams_.mSize, baseBlock.baseM);
    uint64_t nCore = MathUtil::CeilDivision(inputParams_.nSize, baseBlock.baseN);
    if (mMaxTile < nMaxTile || (mMaxTile == nMaxTile && baseNAlign == qmmv3_tiling_const::CUBE_BLOCK)) {
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlign);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = coreNumMN / mCore;
        if (nCore == 0UL) {
            return false;
        }
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlign);
    } else {
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlign);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
        mCore = coreNumMN / nCore;
        if (mCore == 0UL) {
            return false;
        }
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlign);
    }

    while (tempBaseN >= tempBaseM * BASEM_BASEN_RATIO &&
           nCore < coreNumMN / qmmv3_tiling_const::NUM_HALF && tempBaseN != baseNAlign) {
        nCore *= DOUBLE_CORE_NUM;
        mCore = coreNumMN / nCore;
        if (mCore == 0UL) {
            break;
        }
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlign);
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlign);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
    }
    while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO &&
           mCore < coreNumMN / qmmv3_tiling_const::NUM_HALF && tempBaseM != baseMAlign) {
        mCore *= DOUBLE_CORE_NUM;
        nCore = coreNumMN / mCore;
        if (nCore == 0UL) {
            break;
        }
        tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCore), baseMAlign);
        tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCore), baseNAlign);
        mCore = MathUtil::CeilDivision(inputParams_.mSize, tempBaseM);
        nCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
    }

    const uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, baseKAlign);
    uint64_t kValueMax = GetShapeWithDataType(
                             compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM, inputParams_.aDtype) /
                         std::max(tempBaseM, tempBaseN);
    if (kValueMax < baseKAlign) {
        return false;
    }
    baseBlock.baseM = tempBaseM;
    baseBlock.baseN = tempBaseN;
    kValueMax = ops::FloorAlign(kValueMax, baseKAlign);
    baseBlock.baseK = std::min(kValueAlign, kValueMax);
    baseBlock.baseK = baseBlock.baseK > A6_BASEK_LIMIT ?
                          baseBlock.baseK / qmmv3_tiling_const::NUM_HALF :
                          baseBlock.baseK;
    baseBlock.useTailWinLogic = false;
    return true;
}

uint64_t BaseBlockCalculator::CalMaxBasicBlockLimited960(uint64_t shapeSize, uint64_t alignUnit,
                                                         uint64_t l0BufferSize, bool isSplit) const
{
    const uint64_t maxBaseMNWithL0C = compileInfo_.l0cSize / sizeof(int32_t) /
                                      qmmv3_tiling_const::CUBE_BLOCK;
    uint64_t maxBaseBlock = std::min(l0BufferSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / A6_MIN_KL0,
                                     maxBaseMNWithL0C);
    const uint64_t maxBaseMNWithKInner = compileInfo_.l1Size / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
                                         qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
                                         qmmv3_tiling_const::BASIC_BLOCK_SIZE_256;
    if (!inputParams_.transA || inputParams_.transB) {
        maxBaseBlock = std::min(maxBaseBlock, maxBaseMNWithKInner);
    }
    if (isSplit && compileInfo_.l0cSize == A6_SPLIT_MN_L0C_SIZE) {
        maxBaseBlock = std::min(l0BufferSize / A6_MIN_KL0, maxBaseMNWithL0C);
    }
    return std::min(ops::CeilAlign(shapeSize, qmmv3_tiling_const::CUBE_BLOCK),
                    ops::FloorAlign(maxBaseBlock, alignUnit));
}

double BaseBlockCalculator::GetBalanceRate960(uint64_t baseM, uint64_t baseN) const
{
    const uint64_t totalBlockCnt = MathUtil::CeilDivision(inputParams_.mSize, baseM) *
                                   MathUtil::CeilDivision(inputParams_.nSize, baseN);
    const uint64_t round = MathUtil::CeilDivision(totalBlockCnt, static_cast<uint64_t>(compileInfo_.aicNum));
    return static_cast<double>(inputParams_.mSize) * inputParams_.nSize / compileInfo_.aicNum /
           (static_cast<double>(round) * baseM * baseN);
}

uint32_t BaseBlockCalculator::CalShortWinLen960() const
{
    const uint32_t root = static_cast<uint32_t>(std::floor(std::sqrt(static_cast<double>(compileInfo_.aicNum))));
    for (uint32_t factor = root; factor > 0U; --factor) {
        if (compileInfo_.aicNum % factor == 0U) {
            return factor;
        }
    }
    return 1U;
}

bool BaseBlockCalculator::IsMxKOdd960() const
{
    return inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 &&
           ops::CeilDiv(inputParams_.kSize, qmmv3_tiling_const::MX_GROUP_SIZE) %
                   qmmv3_tiling_const::MXFP_MULTI_BASE_SIZE !=
               0UL;
}

bool BaseBlockCalculator::IsBalanceAFullLoad960(uint64_t baseM, uint64_t baseN) const
{
    if (inputParams_.batchA != 1UL || IsMxKOdd960() || IsMxBackwardTrans()) {
        return false;
    }
    const uint64_t singleCoreASize = GetSizeWithDataType(baseM * inputParams_.kSize, inputParams_.aDtype);
    const uint64_t mBlockCnt = ops::CeilDiv(inputParams_.mSize, baseM);
    const uint64_t nBlockCnt = ops::CeilDiv(inputParams_.nSize, baseN);
    const uint32_t winShortEdge = CalShortWinLen960();
    return singleCoreASize <= compileInfo_.l1Size / A6_AFULLLOAD_SINGLE_CORE_A_SCALER &&
           mBlockCnt <= nBlockCnt &&
           (mBlockCnt * nBlockCnt <= compileInfo_.aicNum ||
            (mBlockCnt <= winShortEdge && compileInfo_.aicNum % mBlockCnt == 0UL));
}

void BaseBlockCalculator::GetBaseK960(BaseBlockRes& baseBlock) const
{
    const uint64_t baseMax = std::max(baseBlock.baseM, baseBlock.baseN);
    const uint64_t baseMin = std::min(baseBlock.baseM, baseBlock.baseN);
    const uint64_t baseKAlign = qmmv3_tiling_const::MXFP_DIVISOR_SIZE;
    uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, baseKAlign);
    uint64_t maxBaseK = GetShapeWithDataType(
        compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
            std::max(baseBlock.baseM, baseBlock.baseN),
        inputParams_.aDtype);
    if (baseMax > qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 &&
        compileInfo_.l0cSize == A6_SPLIT_MN_L0C_SIZE) {
        const uint64_t maxSplitBase =
            ops::CeilDiv(ops::CeilDiv(baseMax, qmmv3_tiling_const::CUBE_BLOCK), A6_MAX_SPLIT_MN_NUM) *
            qmmv3_tiling_const::CUBE_BLOCK;
        maxBaseK = GetShapeWithDataType(
            compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
                std::max(maxSplitBase, baseMin),
            inputParams_.aDtype);
    }
    if (kValueAlign <= maxBaseK) {
        kValueAlign = kValueAlign > A6_BASEK_LIMIT ?
                          kValueAlign / qmmv3_tiling_const::NUM_HALF :
                          kValueAlign;
        baseBlock.baseK = ops::CeilAlign(kValueAlign, baseKAlign);
        return;
    }
    if (inputParams_.transA && !inputParams_.transB) {
        maxBaseK = maxBaseK > A6_BASEK_LIMIT ?
                       maxBaseK / qmmv3_tiling_const::NUM_HALF :
                       maxBaseK;
        baseBlock.baseK = ops::FloorAlign(maxBaseK, baseKAlign);
        return;
    }
    if (GetSizeWithDataType(maxBaseK, inputParams_.aDtype) >=
        qmmv3_tiling_const::BASIC_BLOCK_SIZE_256) {
        baseBlock.baseK = ops::FloorAlign(
            maxBaseK,
            GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_256, inputParams_.aDtype));
        baseBlock.baseK = baseBlock.baseK > A6_BASEK_LIMIT ?
                              baseBlock.baseK / qmmv3_tiling_const::NUM_HALF :
                              baseBlock.baseK;
        return;
    }
    constexpr uint64_t baseKCandidates[] = {256UL, 128UL, 64UL};
    for (uint64_t candidate : baseKCandidates) {
        if (maxBaseK >= candidate) {
            baseBlock.baseK = candidate;
            return;
        }
    }
    baseBlock.baseK = 0UL;
}

bool BaseBlockCalculator::ComputeBaseBlockLoadBalance960()
{
    if (compileInfo_.npuArch != NpuArch::DAV_9201 && compileInfo_.npuArch != NpuArch::DAV_9202) {
        OP_LOGE(inputParams_.opName, "The Ascend960 load-balance mode is unsupported on the current architecture.");
        return false;
    }

    BaseBlockRes baseBlock = ComputeBaseBlockPlain960();
    baseBlockRes_ = baseBlock;
    if (!ValidateBaseBlock()) {
        return false;
    }
    if (inputParams_.isPertoken && baseBlock.baseM * baseBlock.baseN > A6_BASIC_BLOCK_LIMIT_ONE_VECTOR) {
        baseBlock.baseM = A6_MAX_BASEM_ONE_VECTOR;
    }
    const uint64_t originBlockCnt = batchCoreCnt_ * ops::CeilDiv(inputParams_.mSize, baseBlock.baseM) *
                                    ops::CeilDiv(inputParams_.nSize, baseBlock.baseN);
    if (originBlockCnt < compileInfo_.aicNum) {
        (void)AdjustSmallShapeBaseBlock960(baseBlock);
    }

    const bool originAFullLoad = IsBalanceAFullLoad960(baseBlock.baseM, baseBlock.baseN);
    const uint64_t originBaseM = baseBlock.baseM;
    const uint64_t originBaseN = baseBlock.baseN;
    const uint64_t totalBlockCnt = ops::CeilDiv(inputParams_.mSize, originBaseM) *
                                   ops::CeilDiv(inputParams_.nSize, originBaseN);
    if (ops::CeilDiv(totalBlockCnt, static_cast<uint64_t>(compileInfo_.aicNum)) >= 10UL) {
        baseBlockRes_ = baseBlock;
        return ValidateBaseBlock();
    }

    const uint64_t baseMAlign = GetBaseMAlignSize();
    const uint64_t baseNAlign = GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE);
    const bool splitM = inputParams_.mSize >= inputParams_.nSize && inputParams_.isMxPerGroup;
    const bool splitN = inputParams_.mSize < inputParams_.nSize && inputParams_.isMxPerGroup;
    const uint64_t maxBaseM =
        CalMaxBasicBlockLimited960(inputParams_.mSize, baseMAlign, compileInfo_.l0aSize, splitM);
    const uint64_t maxBaseN =
        CalMaxBasicBlockLimited960(inputParams_.nSize, baseNAlign, compileInfo_.l0bSize, splitN);
    OP_TILING_CHECK(maxBaseM == 0UL || maxBaseN == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "Ascend960 max base block should be nonzero, baseM: %lu, baseN: %lu.",
                                          maxBaseM, maxBaseN),
                    return false);

    if (platformInfo_ == nullptr) {
        baseBlockRes_ = baseBlock;
        return ValidateBaseBlock();
    }
    std::string coreCntStr = "32";
    std::string ddrRateStr = "31";
    std::string l2RateStr = "100";
    std::string freqStr = "1650";
    platformInfo_->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo_->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    platformInfo_->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    platformInfo_->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);

    A6SocSpecifyParams socParams;
    socParams.freq = static_cast<double>(StrToIntWithDefault(freqStr, A6_DEFAULT_FREQ_MHZ)) / A6_GHZ_TO_MHZ;
    const double coreCnt = static_cast<double>(StrToIntWithDefault(coreCntStr, A6_DEFAULT_CORE_CNT));
    socParams.hbmBw = socParams.freq * coreCnt * StrToIntWithDefault(ddrRateStr, A6_DEFAULT_DDR_RATE) /
                      A6_KB_SIZE;
    socParams.l2Bw = socParams.freq * coreCnt * StrToIntWithDefault(l2RateStr, A6_DEFAULT_L2_RATE) /
                     A6_KB_SIZE;
    if (compileInfo_.npuArch == NpuArch::DAV_9202 && inputParams_.aDtype == ge::DT_FLOAT4_E2M1) {
        socParams.mmaFracN *= A6_COMPUTE_POWER_DOUBLE;
    }
    socParams.CalSingleCoreComputePower();
    if (socParams.hbmBw <= 0.0 || socParams.l2Bw <= 0.0 || socParams.singleCoreComputePower <= 0.0) {
        baseBlockRes_ = baseBlock;
        return ValidateBaseBlock();
    }

    const double cmRange = (static_cast<double>(inputParams_.mSize) + inputParams_.nSize) /
                           (static_cast<double>(inputParams_.mSize) * inputParams_.nSize);
    const double computePower = socParams.singleCoreComputePower * compileInfo_.aicNum;
    const double cubeBoundEdge = socParams.l2Bw / computePower +
                                 (1.0 - socParams.l2Bw / socParams.hbmBw) * cmRange;
    double cubeBoundParam = (static_cast<double>(originBaseM) + originBaseN) /
                            (static_cast<double>(originBaseM) * originBaseN);
    double balanceRate = GetBalanceRate960(originBaseM, originBaseN);

    for (uint64_t curBaseM = maxBaseM; curBaseM != 0UL;) {
        const uint64_t curMaxBaseN = std::min(
            maxBaseN, ops::FloorAlign(compileInfo_.l0cSize / sizeof(int32_t) / curBaseM, baseNAlign));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN != 0UL;) {
            const double curCubeBoundParam = (static_cast<double>(curBaseM) + curBaseN) /
                                             (static_cast<double>(curBaseM) * curBaseN);
            const double curBalanceRate = GetBalanceRate960(curBaseM, curBaseN);
            const bool cubeBoundBetter = curCubeBoundParam <= cubeBoundEdge && curBalanceRate > balanceRate;
            const bool balanceBetter =
                curCubeBoundParam / curBalanceRate < cubeBoundParam / balanceRate ||
                (IsA6DoubleEqual(curCubeBoundParam / curBalanceRate, cubeBoundParam / balanceRate) &&
                 curBalanceRate > balanceRate);
            if (cubeBoundBetter || balanceBetter) {
                baseBlock.baseM = curBaseM;
                baseBlock.baseN = curBaseN;
                cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
            }
            curBaseN = curBaseN <= baseNAlign ? 0UL : curBaseN - baseNAlign;
        }
        curBaseM = curBaseM <= baseMAlign ? 0UL : curBaseM - baseMAlign;
    }

    if (originAFullLoad && !IsBalanceAFullLoad960(baseBlock.baseM, baseBlock.baseN)) {
        baseBlock.baseM = originBaseM;
        baseBlock.baseN = originBaseN;
    }
    GetBaseK960(baseBlock);
    baseBlockRes_ = baseBlock;
    return ValidateBaseBlock();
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

} // namespace optiling

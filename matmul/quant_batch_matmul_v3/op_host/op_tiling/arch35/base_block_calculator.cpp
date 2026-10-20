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
#include "common/inc/op_host/op_const_def_nn.h"
#include "error_util.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include "platform/platform_infos_def.h"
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
    if (dtype == ge::DT_INT4 || dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2 ||
        dtype == Ops::NN::DT_HIFLOAT4) {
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

// SPLITMN_LOC_SIZE 同时被 3510 的 ComputeBaseBlockDefault 与 960 负载均衡（已拆分到
// base_block_load_balance_calculator.cpp）使用，故保留在此。
constexpr uint64_t SPLITMN_LOC_SIZE = 512 * 1024UL;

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
            if (compileInfo_.npuArch == NpuArch::DAV_9201 || compileInfo_.npuArch == NpuArch::DAV_9202) {
                if (!ComputeBaseBlockStreamk960()) {
                    return false;
                }
            } else {
                if (!ComputeBaseBlockStreamK()) {
                    return false;
                }
            }
            break;
        case BaseBlockMode::LOAD_BALANCE:
            return ComputeBaseBlockLoadBalance();
        case BaseBlockMode::DEFAULT:
        default:
            baseBlockRes_ = ComputeBaseBlockDefault();
            break;
    }
    // StreamK base block is bound to split-K scheduling. ASWT base optimization can change baseM/baseN without
    // recomputing streamKCnt and singleCoreK, so skip those adjustments and use the common validation below.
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

BaseBlockRes BaseBlockCalculator::ComputeBaseBlockDefault()
{
    BaseBlockRes curBaseBlock;
    // baseM/baseN/baseK对齐原则
    // 原则1：L1上x1、x2都是NZ排布，转置可选          须满足内轴32B对齐，外轴16对齐
    // 原则2：L0上x1是Zz排布，x2是Zn排布，非转置      须满足baseM、baseN关于16对齐，baseK关于32B对齐
    // 理论上需要同时满足原则1和原则2,但全量化的x1Dtype可取{8bit, 4bit}, x2Dtype可取{8bit, 4bit}
    // sizeof(x1Dtype) <= 1, sizeof(x2Dtype) <= 1
    // baseM满足原则1时，可能是关于32B对齐或关于16对齐，间接满足原则2
    // baseN满足原则1时，可能是关于32B对齐或关于16对齐，间接满足原则2
    // baseK满足32B对齐时，同时满足原则1和原则2

    // baseM/ baseN 能取的最大值,将一个固定位256，另一个根据l0c size的大小来确定.
    // 当前l0c最小256KB,刚好容纳下256*256 的基本块，l0c为512KB，最大基本块是256*512
    uint64_t baseMax = ops::FloorDiv(
        compileInfo_.l0cSize,
        static_cast<uint64_t>(qmmv3_tiling_const::BASIC_BLOCK_SIZE_256) * qmmv3_tiling_const::DATA_SIZE_L0C);

    curBaseBlock.baseM = std::min(inputParams_.mSize,
                                  inputParams_.mSize > inputParams_.nSize ?
                                      baseMax :
                                      static_cast<uint64_t>(qmmv3_tiling_const::BASIC_BLOCK_SIZE_256));
    curBaseBlock.baseM = ops::CeilAlign(curBaseBlock.baseM, GetBaseMAlignSize());

    curBaseBlock.baseN = std::min(inputParams_.nSize,
                                  inputParams_.mSize > inputParams_.nSize ?
                                      static_cast<uint64_t>(qmmv3_tiling_const::BASIC_BLOCK_SIZE_256) :
                                      baseMax);
    curBaseBlock.baseN = ops::CeilAlign(curBaseBlock.baseN, GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));

    uint64_t baseKDefaultSize = static_cast<uint64_t>(
        GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_128, inputParams_.aDtype));
    curBaseBlock.baseK = ops::CeilAlign(std::min(baseKDefaultSize, inputParams_.kSize), GetBaseKAlignUnit());

    if (!(inputParams_.transA && !inputParams_.transB) && compileInfo_.l0cSize == SPLITMN_LOC_SIZE) {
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

uint64_t BaseBlockCalculator::AdjustBaseBlockToFitL0AForK(BaseBlockRes& baseBlockInit, uint64_t& skSingleCoreK,
                                                          uint64_t baseKAlignNum, uint64_t baseMAlignNum,
                                                          uint64_t baseNAlignNum)
{
    uint64_t l0aPerK = compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / baseKAlignNum;
    baseBlockInit.baseM = std::min(ops::FloorAlign(l0aPerK, baseMAlignNum), baseBlockInit.baseM);
    baseBlockInit.baseN = std::min(ops::FloorAlign(l0aPerK, baseNAlignNum), baseBlockInit.baseN);
    uint64_t baseKValueMax = ops::FloorAlign(
        compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
            GetSizeWithDataType(std::max(baseBlockInit.baseM, baseBlockInit.baseN), inputParams_.aDtype),
        baseKAlignNum);
    uint64_t mCnt = MathUtil::CeilDivision(inputParams_.mSize, baseBlockInit.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(inputParams_.nSize, baseBlockInit.baseN);
    uint64_t totalCnt = mCnt * nCnt;
    uint64_t kCnt = ops::FloorDiv(static_cast<uint64_t>(compileInfo_.aicNum), totalCnt);
    skSingleCoreK = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.kSize, kCnt), baseKAlignNum);
    return baseKValueMax;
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

bool BaseBlockCalculator::ComputeBaseBlockStreamk960()
{
    if (!inputParams_.isMxPerGroup && !inputParams_.isHif4PerGroup && !inputParams_.isPerTensor &&
        !inputParams_.isDoubleScale) {
        OP_LOGD(inputParams_.opName, "ComputeBaseBlockStreamk960 isn't supported on this quantmode.");
        return false;
    }

    uint64_t baseKAlignNum = GetBaseKAlignUnit();
    uint64_t baseMAlignNum = GetBaseMAlignSize();
    uint64_t baseNAlignNum = GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE);
    uint64_t baseMax = ops::FloorAlign(
        std::min(compileInfo_.l0cSize, compileInfo_.ubSize) /
            (qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 * qmmv3_tiling_const::DATA_SIZE_L0C),
        GetShapeWithDataType(qmmv3_tiling_const::L1_ALIGN_SIZE, inputParams_.aDtype));

    BaseBlockRes baseBlockInit;

    baseBlockInit.baseM = std::min(
        inputParams_.mSize,
        static_cast<uint64_t>(inputParams_.mSize >= inputParams_.nSize ? baseMax :
                                                                         qmmv3_tiling_const::BASIC_BLOCK_SIZE_256));
    baseBlockInit.baseM = ops::CeilAlign(baseBlockInit.baseM, GetBaseMAlignSize());
    baseBlockInit.baseN = std::min(
        inputParams_.nSize,
        static_cast<uint64_t>(inputParams_.mSize < inputParams_.nSize ? baseMax :
                                                                        qmmv3_tiling_const::BASIC_BLOCK_SIZE_256));
    baseBlockInit.baseN = ops::CeilAlign(baseBlockInit.baseN, GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));

    uint64_t mCnt = MathUtil::CeilDivision(inputParams_.mSize, baseBlockInit.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(inputParams_.nSize, baseBlockInit.baseN);
    uint64_t totalCnt = mCnt * nCnt;

    uint64_t skSingleCoreK = inputParams_.kSize;
    uint64_t kCnt = 1UL;
    if (totalCnt % compileInfo_.aicNum == 0) {
        // m,n 分核数刚好共所有核计算整轮。
        OP_LOGD(inputParams_.opName, "ComputeBaseBlockStreamk960 isn't suitable on this case.");
        return false;
    }

    if (totalCnt <= compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF) {
        if (mCnt > compileInfo_.aicNum / SMALL_MN_EXPAND_RATIO &&
            mCnt < compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF) {
            mCnt = compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF;
        }
        if (nCnt > compileInfo_.aicNum / SMALL_MN_EXPAND_RATIO &&
            nCnt < compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF) {
            nCnt = compileInfo_.aicNum / qmmv3_tiling_const::NUM_HALF;
        }
    }
    totalCnt = mCnt * nCnt;
    baseBlockInit.baseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCnt), baseMAlignNum);
    baseBlockInit.baseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCnt), baseNAlignNum);
    kCnt = ops::FloorDiv(static_cast<uint64_t>(compileInfo_.aicNum), totalCnt % compileInfo_.aicNum);
    skSingleCoreK = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.kSize, kCnt), baseKAlignNum);

    // 当min(l0c,ub)>256KB时 baseMax初始值可能大于256，K内轴有baseK 128对齐的限制，会导致下边ops::FloorAlign得到值为0
    uint64_t baseKValueMax = ops::FloorAlign(
        compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
            GetSizeWithDataType(std::max(baseBlockInit.baseM, baseBlockInit.baseN), inputParams_.aDtype),
        baseKAlignNum);
    // 当baseM/baseN取值过大导致L0A中给basek的空间为0，反向计算 M/N 方向最大能分配多少，然后基于缩减后的 baseM/baseN
    // 重新计算 baseKValueMax
    if (baseKValueMax == 0) {
        baseKValueMax = AdjustBaseBlockToFitL0AForK(baseBlockInit, skSingleCoreK, baseKAlignNum, baseMAlignNum,
                                                    baseNAlignNum);
    }
    baseBlockInit.baseK = std::min(baseKValueMax, static_cast<uint64_t>(skSingleCoreK));

    OP_TILING_CHECK(baseBlockInit.baseM == 0UL || baseBlockInit.baseN == 0UL || baseBlockInit.baseK == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "BaseM, baseN and baseK should be greater than 0, but baseM: %lu, baseN: "
                                          "%lu, baseK: %lu, and skSingleCoreK: %lu",
                                          baseBlockInit.baseM, baseBlockInit.baseN, baseBlockInit.baseK, skSingleCoreK),
                    return false);

    kCnt = MathUtil::CeilDivision(inputParams_.kSize, skSingleCoreK);
    baseBlockInit.streamKCnt = kCnt;
    baseBlockInit.singleCoreK = skSingleCoreK;
    baseBlockRes_ = baseBlockInit;
    return true;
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
    return HasPerGroupScale(inputParams_) ?
               qmmv3_tiling_const::MXFP_DIVISOR_SIZE :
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
    // baseK对齐规则（按960）：K为内轴(A转B不转)时按量化模式区分——MX/HIF4取64、其他取32B；
    // K为外轴时统一128B。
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
        isSmallShapeAdjustValid_ = true;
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
    return (inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 || inputParams_.isHif4PerGroup) &&
           (inputParams_.transA || !inputParams_.transB);
}

} // namespace optiling

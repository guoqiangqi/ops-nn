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
 * \file base_block_load_balance_calculator.cpp
 * \brief DAV_9201/9202(960DT/960PR) 负载均衡基块搜索，自 base_block_calculator.cpp 拆分，
 *        保留 PR 的 StreamK/负载均衡实现。
 */
#include "base_block_calculator.h"
#include "common/inc/op_host/op_const_def_nn.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "platform/platform_infos_def.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include "util/math_util.h"

namespace {
// ---- DAV_9201/9202(960DT/960PR) load-balance base-block search constants ----
// Pertoken 结果由一个 AIV 在 9201/9202 上产生：限制单次向量计算的 base tile 面积。
constexpr uint32_t LB_BASIC_BLOCK_LIMIT_ONE_VECTOR = 32768; // 128 * 256
constexpr uint64_t LB_MAX_BASEM_ONE_VECTOR = 128UL;
// L0C 为 512KB 时，需要拆分 M/N 以保持 baseK 在 L0A 内。
constexpr uint64_t LB_SPLITMN_LOC_SIZE = 512UL * 1024UL;
constexpr uint64_t LB_MAX_SPLITNM_NUM = 2UL;
constexpr double LB_DOUBLE_EQUAL_EPS = 0.00001;
constexpr uint64_t LB_COMPUTE_POWER_DOUBLE = 2UL;
// 超限 baseK 候选在此支持的 tiling 范围内减半。
constexpr uint64_t LB_BASEK_LIMIT = 4095UL;
// 由大到小的 fallback baseK 候选。
const std::vector<uint64_t> LB_BASE_K_CANDIDATE = {256UL, 128UL, 64UL, 32UL};
// 平台规格未提供参数时的默认值（v120/950 类）。
constexpr uint64_t LB_DEFAULT_FREQ_MHZ = 1650UL;
constexpr uint64_t LB_DEFAULT_DDR_RATE = 31UL;
constexpr uint64_t LB_DEFAULT_L2_RATE = 100UL;
constexpr uint64_t LB_DEFAULT_CORE_CNT = 32UL;
constexpr uint64_t LB_KB_SIZE = 1024UL;

// 平台规格字符串转数值，非法/负值/未完全解析时回退默认值。
int64_t LbStrToIntWithDefault(const std::string& str, int64_t defaultValue)
{
    if (str.empty()) {
        return defaultValue;
    }
    try {
        size_t pos = 0;
        long long parsed = std::stoll(str, &pos, 10); // 10：十进制
        if (pos != str.size() || parsed < 0) {
            return defaultValue;
        }
        return static_cast<int64_t>(parsed);
    } catch (const std::exception&) {
        return defaultValue;
    }
}
} // namespace

namespace optiling {

using Ops::NN::MathUtil;

// ================= 960(DAV_9201/9202) StreamK/负载均衡基块算法（源自ops-nn-dev cann_out）=================

BaseBlockCalculator::BaseBlockCalculator(const QuantBatchMatmulInfo& inputInfo,
                                         const QuantBatchMatmulV3CompileInfo& compileInfo,
                                         fe::PlatFormInfos* platformInfo)
    : inputParams_(inputInfo),    // 初始化引用成员
      compileInfo_(compileInfo),  // 初始化引用成员
      platformInfo_(platformInfo) // 初始化引用成员
{
    // 构造函数体
}

bool BaseBlockCalculator::GetSocSpecAdjustBalanceInfo(SocSpecifyParams& outInfo) const
{
    if (platformInfo_ == nullptr) {
        return false;
    }
    std::string coreCntStr = "32";
    std::string ddrRateStr = "31";
    std::string l2RateStr = "100";
    std::string freqStr = "1650";

    platformInfo_->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo_->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    platformInfo_->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    platformInfo_->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);

    outInfo.freq = LbStrToIntWithDefault(freqStr, LB_DEFAULT_FREQ_MHZ) / static_cast<double>(GHZ_TO_MHZ);
    outInfo.hbmBw = outInfo.freq * LbStrToIntWithDefault(coreCntStr, LB_DEFAULT_CORE_CNT) *
                    LbStrToIntWithDefault(ddrRateStr, LB_DEFAULT_DDR_RATE) / LB_KB_SIZE;
    outInfo.l2Bw = outInfo.freq * LbStrToIntWithDefault(coreCntStr, LB_DEFAULT_CORE_CNT) *
                   LbStrToIntWithDefault(l2RateStr, LB_DEFAULT_L2_RATE) / LB_KB_SIZE;

    if (compileInfo_.npuArch == NpuArch::DAV_9202 &&
        (inputParams_.isHif4PerGroup || (inputParams_.isMxPerGroup && inputParams_.aDtype == ge::DT_FLOAT4_E2M1))) {
        outInfo.mmadFracN *= LB_COMPUTE_POWER_DOUBLE;
    }

    if (!outInfo.CalSingleCoreComputePower()) {
        OP_LOGE(inputParams_.opName, "CalSingleCoreComputePower failed: invalid soc spec params.");
        return false;
    }
    return true;
}

bool BaseBlockCalculator::RearrangeBasicBlock(BaseBlockRes baseBlockInit)
{
    // 是否按小shape 逻辑调整, 这部分也放在外部调用
    isSmallShapeAdjustValid_ = false;
    uint64_t oriBlock = GetBatchCoreCnt() * ops::CeilDiv(inputParams_.mSize, baseBlockInit.baseM) *
                        ops::CeilDiv(inputParams_.nSize, baseBlockInit.baseN);
    bool isSmallBlock = oriBlock < compileInfo_.aicNum;
    if (isSmallBlock) {
        // 复用统一的AdjustBaseBlockDefault：以baseBlockRes_为工作区，应用调整时置位isSmallShapeAdjustValid_，
        // 调用方据此决定是否采纳（baseK对齐按960规则，baseN对齐用bDtype，超限对齐折半）。
        baseBlockRes_ = baseBlockInit;
        if (!AdjustBaseBlockDefault()) {
            return false;
        }
    }
    return true;
}
double BaseBlockCalculator::CalBalanceRate(uint64_t baseM, uint64_t baseN) const
{
    uint64_t singleCoreMaxRound = MathUtil::CeilDivision(
        MathUtil::CeilDivision(inputParams_.mSize, baseM) * MathUtil::CeilDivision(inputParams_.nSize, baseN),
        compileInfo_.aicNum);
    return static_cast<double>(inputParams_.mSize) * inputParams_.nSize / compileInfo_.aicNum /
           (singleCoreMaxRound * baseM * baseN);
}

bool BaseBlockCalculator::ComputeBaseBlockLoadBalance()
{
    if (compileInfo_.npuArch != NpuArch::DAV_9201 && compileInfo_.npuArch != NpuArch::DAV_9202) {
        OP_LOGE(inputParams_.opName, "ComputeBaseBlockLoadBalance isn't supported on this platform.");
        return false;
    }

    BaseBlockRes baseBlockInit = ComputeBaseBlockDefault();
    if (inputParams_.isPertoken && baseBlockInit.baseM * baseBlockInit.baseN > LB_BASIC_BLOCK_LIMIT_ONE_VECTOR) {
        baseBlockInit.baseM = LB_MAX_BASEM_ONE_VECTOR;
    }
    if (!RearrangeBasicBlock(baseBlockInit)) {
        return false;
    }
    if (isSmallShapeAdjustValid_) {
        baseBlockInit = baseBlockRes_;
    }
    bool curIsAFullLoad = IsBalanceAFullLoad(baseBlockInit.baseM, baseBlockInit.baseN);
    uint64_t curM = baseBlockInit.baseM;
    uint64_t curN = baseBlockInit.baseN;
    uint64_t curTatolBlockCnt = ops::CeilDiv(inputParams_.mSize, curM) * ops::CeilDiv(inputParams_.nSize, curN);
    // 计算达10轮及以上，避免局部最优，用默认基本块。
    if (ops::CeilDiv(curTatolBlockCnt, static_cast<uint64_t>(compileInfo_.aicNum)) >= 10) {
        baseBlockRes_ = baseBlockInit;
        return true;
    }
    uint64_t baseMAlign = GetBaseMAlignSize();
    uint64_t baseNAlign = GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE);
    bool mIsSplite = inputParams_.mSize >= inputParams_.nSize &&
                     (inputParams_.isMxPerGroup || inputParams_.isHif4PerGroup);
    bool nIsSplite = inputParams_.mSize < inputParams_.nSize &&
                     (inputParams_.isMxPerGroup || inputParams_.isHif4PerGroup);

    uint64_t maxBaseM = CalMaxBasicBlockLimited(inputParams_.mSize, baseMAlign, compileInfo_.l0aSize, mIsSplite);
    uint64_t maxBaseN = CalMaxBasicBlockLimited(inputParams_.nSize, baseNAlign, compileInfo_.l0bSize, nIsSplite);

    OP_TILING_CHECK(maxBaseM == 0UL, CUBE_INNER_ERR_REPORT(inputParams_.opName, "The computed maxBaseM is zero."),
                    return false);
    OP_TILING_CHECK(maxBaseN == 0UL, CUBE_INNER_ERR_REPORT(inputParams_.opName, "The computed maxBaseN is zero."),
                    return false);

    SocSpecifyParams socSpecAdjustBalanceInfo;
    bool isGot = GetSocSpecAdjustBalanceInfo(socSpecAdjustBalanceInfo);
    if (!isGot) {
        OP_LOGE(inputParams_.opName, "SocSpecAdjustBalanceInfo is not found on this platform.");
        baseBlockRes_ = baseBlockInit;
        return true;
    }
    // singleCoreComputePower 已在 GetSocSpecAdjustBalanceInfo 内计算并校验，此处无需重复调用。

    double cmRange = (static_cast<double>(inputParams_.mSize) + inputParams_.nSize) /
                     (static_cast<double>(inputParams_.mSize) * inputParams_.nSize);
    double computePower = socSpecAdjustBalanceInfo.singleCoreComputePower * compileInfo_.aicNum;

    double cubeBoundEdge = (socSpecAdjustBalanceInfo.l2Bw / computePower) +
                           (1 - socSpecAdjustBalanceInfo.l2Bw / socSpecAdjustBalanceInfo.hbmBw) * cmRange;
    // 考虑scale的影响
    double cubeBoundParam = (static_cast<double>(curM) + curN) / (static_cast<double>(curM) * curN);
    double balanceRate = CalBalanceRate(curM, curN);
    for (uint64_t curBaseM = maxBaseM; curBaseM >= 1 && curBaseM <= maxBaseM; curBaseM -= baseMAlign) {
        uint64_t curMaxBaseN = std::min(maxBaseN,
                                        ops::FloorAlign(compileInfo_.l0cSize / sizeof(int32_t) / curBaseM, baseNAlign));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN >= 1 && curBaseN <= curMaxBaseN; curBaseN -= baseNAlign) {
            double curCubeBoundParam = (static_cast<double>(curBaseM) + curBaseN) /
                                       (static_cast<double>(curBaseM) * curBaseN);
            double curBalanceRate = CalBalanceRate(curBaseM, curBaseN);
            bool cubeBoundCond = curCubeBoundParam <= cubeBoundEdge && curBalanceRate > balanceRate;
            bool balanceCond = ((curCubeBoundParam / curBalanceRate) < (cubeBoundParam / balanceRate)) ||
                               (IsDoubleEqual(curCubeBoundParam / curBalanceRate, cubeBoundParam / balanceRate) &&
                                curBalanceRate > balanceRate);
            if (cubeBoundCond || balanceCond) {
                baseBlockInit.baseM = ops::CeilAlign(curBaseM, GetBaseMAlignSize());
                baseBlockInit.baseN = ops::CeilAlign(curBaseN, GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE));
                cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
            }
        }
    }

    if (curIsAFullLoad && !IsBalanceAFullLoad(baseBlockInit.baseM, baseBlockInit.baseN)) {
        baseBlockInit.baseM = curM;
        baseBlockInit.baseN = curN;
    }
    GetBaseK(baseBlockInit);
    if (CheckBaseDimNum(baseBlockInit)) {
        baseBlockRes_ = baseBlockInit;
        return true;
    }
    return false;
}

bool BaseBlockCalculator::IsBalanceAFullLoad(uint64_t baseM, uint64_t baseN) const
{
    uint32_t winShortEdge = 0;
    uint64_t mBlockCnt = 0UL;
    uint64_t nBlockCnt = 0UL;
    if (inputParams_.batchA != 1UL || IsMxKOdd() || IsMxBackwardTrans()) {
        return false;
    }
    uint64_t singleCoreASize = GetSizeWithDataType(static_cast<uint64_t>(baseM) * inputParams_.kSize,
                                                   inputParams_.aDtype);
    winShortEdge = CalShortWinLen();
    mBlockCnt = ops::CeilDiv(inputParams_.mSize, baseM);
    nBlockCnt = ops::CeilDiv(inputParams_.nSize, baseN);
    //  mcnt为1 or 2 or 4时，ASW可保证所有核上的计算对M的依赖不换行，可做A(分核/不分核)全载
    return singleCoreASize <= compileInfo_.l1Size / qmmv3_tiling_const::AFULLLOAD_SINGLE_CORE_A_SCALER &&
           mBlockCnt <= nBlockCnt &&
           (mBlockCnt * nBlockCnt <= compileInfo_.aicNum ||
            (mBlockCnt <= winShortEdge && compileInfo_.aicNum % mBlockCnt == 0));
}

bool BaseBlockCalculator::IsDoubleEqual(double a, double b) const
{
    double diff = a - b;
    return diff > -LB_DOUBLE_EQUAL_EPS && diff < LB_DOUBLE_EQUAL_EPS;
}

void BaseBlockCalculator::GetBaseK(BaseBlockRes& baseBlockTemp)
{
    uint64_t baseMax = std::max(baseBlockTemp.baseM, baseBlockTemp.baseN);
    uint64_t baseMin = std::min(baseBlockTemp.baseM, baseBlockTemp.baseN);

    uint64_t kValueAlign = ops::CeilAlign(static_cast<uint64_t>(inputParams_.kSize),
                                          inputParams_.isMxPerGroup ? qmmv3_tiling_const::MXFP_DIVISOR_SIZE :
                                                                      GetShapeWithDataType(32UL, inputParams_.aDtype));
    uint64_t maxBaseK = GetShapeWithDataType(compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
                                                 std::max(baseBlockTemp.baseM, baseBlockTemp.baseN),
                                             inputParams_.aDtype);

    if (baseMax > qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 && compileInfo_.l0cSize == LB_SPLITMN_LOC_SIZE) {
        uint64_t maxSplitedBase = ops::CeilDiv(ops::CeilDiv(baseMax, qmmv3_tiling_const::CUBE_BLOCK),
                                               LB_MAX_SPLITNM_NUM) *
                                  qmmv3_tiling_const::CUBE_BLOCK;
        maxBaseK = GetShapeWithDataType(
            compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / std::max(maxSplitedBase, baseMin),
            inputParams_.aDtype);
    }

    if (kValueAlign <= maxBaseK) {
        kValueAlign = kValueAlign > LB_BASEK_LIMIT ? kValueAlign / qmmv3_tiling_const::NUM_HALF : kValueAlign;
        baseBlockTemp.baseK = ops::CeilAlign(kValueAlign, inputParams_.isMxPerGroup ?
                                                              qmmv3_tiling_const::MXFP_DIVISOR_SIZE :
                                                              GetShapeWithDataType(32UL, inputParams_.aDtype));
        return;
    }

    if (inputParams_.transA && !inputParams_.transB) {
        maxBaseK = maxBaseK > LB_BASEK_LIMIT ? maxBaseK / qmmv3_tiling_const::NUM_HALF : maxBaseK;
        baseBlockTemp.baseK = ops::FloorAlign(maxBaseK, inputParams_.isMxPerGroup ?
                                                            qmmv3_tiling_const::MXFP_DIVISOR_SIZE :
                                                            GetShapeWithDataType(32UL, inputParams_.aDtype));
        return;
    }

    if (GetSizeWithDataType(maxBaseK, inputParams_.aDtype) >= qmmv3_tiling_const::BASIC_BLOCK_SIZE_256) {
        baseBlockTemp.baseK = ops::FloorAlign(
            maxBaseK,
            GetShapeWithDataType(static_cast<uint64_t>(qmmv3_tiling_const::BASIC_BLOCK_SIZE_256), inputParams_.aDtype));
        baseBlockTemp.baseK = baseBlockTemp.baseK > LB_BASEK_LIMIT ?
                                  baseBlockTemp.baseK / qmmv3_tiling_const::NUM_HALF :
                                  baseBlockTemp.baseK;
        return;
    }

    for (uint64_t baseK : LB_BASE_K_CANDIDATE) {
        if (maxBaseK >= baseK) {
            OP_TILING_CHECK(
                baseK == 32UL && IsBaseK64Aligned(inputParams_.aDtype),
                CUBE_INNER_ERR_REPORT(
                    inputParams_.opName,
                    "When BaseK is 32, dtype of x must not be MXFP8, FLOAT4, INT4 or HIFLOAT4, actual BaseK is %lu, "
                    "dtype of x is %s",
                    baseK, ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str()),
                return);
            baseBlockTemp.baseK = baseK;
            return;
        }
    }
}

bool BaseBlockCalculator::IsBaseK64Aligned(const ge::DataType dtype) const
{
    if (inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 || dtype == ge::DT_INT4 || dtype == Ops::NN::DT_HIFLOAT4) {
        return true;
    }
    return false;
}

bool BaseBlockCalculator::CheckBaseDimNum(const BaseBlockRes& baseBlockTemp) const
{
    OP_TILING_CHECK(baseBlockTemp.baseM == 0UL || baseBlockTemp.baseN == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "The baseM, baseN should be greater than 0, but baseM: %lu, baseN: %lu ",
                                          baseBlockTemp.baseM, baseBlockTemp.baseN),
                    return false);
    OP_TILING_CHECK(baseBlockTemp.baseK == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "The baseK should be greater than 0, but basek: %lu ",
                                          baseBlockTemp.baseK),
                    return false);
    return true;
}

bool BaseBlockCalculator::IsMxKOdd() const
{
    return inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 &&
           ops::CeilDiv(inputParams_.kSize, qmmv3_tiling_const::MX_GROUP_SIZE) %
                   qmmv3_tiling_const::MXFP_MULTI_BASE_SIZE !=
               0;
}

uint32_t BaseBlockCalculator::CalShortWinLen() const
{
    float sqtrNum = std::sqrt(compileInfo_.aicNum * 1.0f);
    for (uint32_t i = std::floor(sqtrNum); i >= 1; i--) {
        if (compileInfo_.aicNum % i == 0) {
            return i;
        }
    }
    return uint32_t(1);
}

uint64_t BaseBlockCalculator::CalMaxBasicBlockLimited(uint64_t shapeSize, uint64_t alignUnit, uint64_t l0BufferSize,
                                                      bool isSplite) const
{
    // BufferSize限制
    uint64_t minKL0 = 128UL;
    uint64_t maxBaseMNWithL0C = compileInfo_.l0cSize / sizeof(int32_t) / qmmv3_tiling_const::CUBE_BLOCK;
    uint64_t maxBaseBlock = std::min(l0BufferSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM / minKL0, maxBaseMNWithL0C);

    // k内轴限制，k轴内轴需对齐256Byte
    uint64_t maxBaseMNWithKInner = compileInfo_.l1Size / qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
                                   qmmv3_tiling_const::DOUBLE_BUFFER_NUM /
                                   static_cast<uint64_t>(qmmv3_tiling_const::BASIC_BLOCK_SIZE_256);
    maxBaseBlock = !inputParams_.transA || inputParams_.transB ? std::min(maxBaseBlock, maxBaseMNWithKInner) :
                                                                 maxBaseBlock;

    if (isSplite && compileInfo_.l0cSize == LB_SPLITMN_LOC_SIZE) {
        maxBaseBlock = std::min(l0BufferSize / minKL0, maxBaseMNWithL0C);
    }

    // 由输入Shape限制更新
    maxBaseBlock = std::min(ops::CeilAlign(shapeSize, qmmv3_tiling_const::CUBE_BLOCK),
                            ops::FloorAlign(maxBaseBlock, alignUnit));
    return maxBaseBlock;
}

uint64_t BaseBlockCalculator::GetBaseKAlignUnit() const
{
    uint64_t baseKAlignNum;
    if (!inputParams_.transA || inputParams_.transB) {
        baseKAlignNum = GetShapeWithDataType(qmmv3_tiling_const::L2_ALIGN_SIZE, inputParams_.aDtype);
    } else if (inputParams_.isMxPerGroup || inputParams_.isHif4PerGroup) {
        baseKAlignNum = GetShapeWithDataType(qmmv3_tiling_const::MXFP_DIVISOR_SIZE, inputParams_.aDtype);
    } else {
        baseKAlignNum = GetShapeWithDataType(qmmv3_tiling_const::BASIC_BLOCK_SIZE_32, inputParams_.aDtype);
    }

    return baseKAlignNum;
}

} // namespace optiling

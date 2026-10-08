/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file streamk_base_block_calculator.cpp
 * \brief
 */

#include "streamk_base_block_calculator.h"
#include "error_util.h"
#include "platform/soc_spec.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include "platform/platform_infos_def.h"

using Ops::NN::MathUtil;

namespace {
using namespace optiling;
using platform_ascendc::SocVersion;

constexpr uint64_t CUBE_BLOCK = 16UL;
constexpr uint64_t L1_ALIGN_SIZE = 32UL;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32UL;

constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;
constexpr uint32_t BASIC_BLOCK_LIMIT_ONE_VECTOR = 32768; // 128*256
constexpr uint64_t MAX_BASEM_ONE_VECTOR = 128UL;

constexpr uint32_t NUM_HALF = 2U;
constexpr uint32_t NUM_THREE = 3U;
constexpr uint32_t DOUBLE_CORE_NUM = 2U;
constexpr uint32_t DB_SIZE = 2U;

constexpr uint64_t L2_ALIGN_SIZE = 128UL;

constexpr uint64_t BASEM_BASEN_RATIO = 2UL;
constexpr uint64_t BASEK_LIMIT = 4095UL;
constexpr uint64_t MX_GROUP_SIZE = 32UL;
constexpr uint32_t DATA_SIZE_L0C = 4U;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128U;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256U;
constexpr uint64_t BASIC_BLOCK_SIZE_32 = 32UL;
constexpr uint64_t SPLITMN_LOC_SIZE = 512 * 1024UL;
constexpr uint64_t MAX_SPLITNM_NUM = 2UL;
constexpr double DOUBLE_EQUAL_EPS = 0.00001;
constexpr uint64_t AFULLLOAD_SINGBLE_CORE_A_SCALER = 2UL;
constexpr uint64_t COMPUTE_POWER_DOUBLE = 2UL;
const std::vector<uint64_t> baseKCandidate = {256UL, 128UL, 64UL, 32UL};

constexpr uint64_t DEFAULT_FREQ_V120 = 1650UL;
constexpr uint64_t DEFAULT_DDR_RATE = 31UL;
constexpr uint64_t DEFAULT_L2_RATE = 100UL;
constexpr uint64_t DEFAULT_CORE_CNT = 32UL;
constexpr uint64_t KB_SIZE = 1024UL;

static int64_t StrToIntWithDefault(const std::string& str, int64_t defaultValue)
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

void AdjustBasicBlockInit(const QuantBatchMatmulInfo& inputParams, uint64_t& baseMAlignNum, uint64_t& baseNAlignNum,
                          uint64_t& baseKAlignNum)
{
    baseMAlignNum = inputParams.transA ? GetShapeWithDataType(L2_ALIGN_SIZE, inputParams.aDtype) : CUBE_BLOCK;
    baseNAlignNum = inputParams.transB ? CUBE_BLOCK : GetShapeWithDataType(L2_ALIGN_SIZE, inputParams.aDtype);
    if (!inputParams.transA || inputParams.transB) {
        baseKAlignNum = GetShapeWithDataType(L2_ALIGN_SIZE, inputParams.aDtype);
    } else if (inputParams.isMxPerGroup || inputParams.isHif4PerGroup) {
        baseKAlignNum = GetShapeWithDataType(MXFP_DIVISOR_SIZE, inputParams.aDtype);
    } else {
        baseKAlignNum = GetShapeWithDataType(BASIC_BLOCK_SIZE_32, inputParams.aDtype);
    }
}

StreamkBaseBlockRes AdjustBasicBlockDefault(const QuantBatchMatmulInfo&, const QuantBatchMatmulV3CompileInfo&,
                                            const StreamkBaseBlockRes& baseBlockInit, bool&, bool)
{
    return baseBlockInit;
}

StreamkBaseBlockRes AdjustBasicBlock91095(const QuantBatchMatmulInfo& inputParams,
                                          const QuantBatchMatmulV3CompileInfo& compileInfo,
                                          const StreamkBaseBlockRes& baseBlockInit, bool& isSmallShapeAdjustValid,
                                          bool useBasicAPI)
{
    StreamkBaseBlockRes baseBlockOut = baseBlockInit;
    uint64_t baseMAlignNum, baseNAlignNum, baseKAlignNum;
    AdjustBasicBlockInit(inputParams, baseMAlignNum, baseNAlignNum, baseKAlignNum);

    uint64_t mMaxtile = MathUtil::CeilDivision(inputParams.mSize, baseMAlignNum);
    uint64_t nMaxtile = MathUtil::CeilDivision(inputParams.nSize, baseNAlignNum);
    uint64_t tempBaseM = baseBlockInit.baseM;
    uint64_t tempBaseN = baseBlockInit.baseN;
    uint64_t coreNumMN = compileInfo.aicNum / (useBasicAPI ? inputParams.batchC : 1UL);

    if (mMaxtile * nMaxtile >= coreNumMN || (!inputParams.transA && inputParams.transB)) {
        uint64_t mCore = MathUtil::CeilDivision(inputParams.mSize, baseBlockInit.baseM);
        uint64_t nCore = MathUtil::CeilDivision(inputParams.nSize, baseBlockInit.baseN);

        if (mMaxtile < nMaxtile || (mMaxtile == nMaxtile && baseNAlignNum == CUBE_BLOCK)) {
            tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams.mSize, mCore), baseMAlignNum);
            mCore = MathUtil::CeilDivision(inputParams.mSize, tempBaseM);
            nCore = coreNumMN / mCore;
            tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams.nSize, nCore), baseNAlignNum);
        } else {
            tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams.nSize, nCore), baseNAlignNum);
            nCore = MathUtil::CeilDivision(inputParams.nSize, tempBaseN);
            mCore = coreNumMN / nCore;
            tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams.mSize, mCore), baseMAlignNum);
        }

        while (tempBaseN >= tempBaseM * BASEM_BASEN_RATIO && nCore < coreNumMN / NUM_HALF &&
               tempBaseN != baseNAlignNum) {
            nCore = nCore * DOUBLE_CORE_NUM;
            mCore = coreNumMN / nCore;
            tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams.mSize, mCore), baseMAlignNum);
            tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams.nSize, nCore), baseNAlignNum);
            mCore = MathUtil::CeilDivision(inputParams.mSize, static_cast<uint64_t>(tempBaseM));
            nCore = MathUtil::CeilDivision(inputParams.nSize, static_cast<uint64_t>(tempBaseN));
        }
        while (tempBaseM >= tempBaseN * BASEM_BASEN_RATIO && mCore < coreNumMN / NUM_HALF &&
               tempBaseM != baseMAlignNum) {
            mCore = mCore * DOUBLE_CORE_NUM;
            nCore = coreNumMN / mCore;
            tempBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams.mSize, mCore), baseMAlignNum);
            tempBaseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams.nSize, nCore), baseNAlignNum);
            mCore = MathUtil::CeilDivision(inputParams.mSize, static_cast<uint64_t>(tempBaseM));
            nCore = MathUtil::CeilDivision(inputParams.nSize, static_cast<uint64_t>(tempBaseN));
        }

        uint64_t kValueAlign = ops::CeilAlign(static_cast<uint64_t>(inputParams.kSize), baseKAlignNum);
        uint64_t kValueMax = GetShapeWithDataType(compileInfo.l0aSize / DB_SIZE, inputParams.aDtype) /
                             std::max(tempBaseM, tempBaseN);
        if (kValueMax >= baseKAlignNum) {
            baseBlockOut.baseM = tempBaseM;
            baseBlockOut.baseN = tempBaseN;

            kValueMax = ops::FloorAlign(kValueMax, baseKAlignNum);
            baseBlockOut.baseK = std::min(kValueAlign, kValueMax);
            baseBlockOut.baseK = baseBlockOut.baseK > BASEK_LIMIT ? baseBlockOut.baseK / NUM_HALF : baseBlockOut.baseK;
            isSmallShapeAdjustValid = true;
        }
    }
    return baseBlockOut;
}

StreamkBaseBlockRes AdjustBasicBlock91096(const QuantBatchMatmulInfo& inputParams,
                                          const QuantBatchMatmulV3CompileInfo& compileInfo,
                                          const StreamkBaseBlockRes& baseBlockInit, bool& isSmallShapeAdjustValid,
                                          bool useBasicAPI)
{
    if (inputParams.isPertoken) {
        return baseBlockInit;
    }
    return AdjustBasicBlock91095(inputParams, compileInfo, baseBlockInit, isSmallShapeAdjustValid, useBasicAPI);
}

StreamkBaseBlockRes AdjustBasicBlockMmadS8S4(const QuantBatchMatmulInfo& inputParams,
                                             const QuantBatchMatmulV3CompileInfo& compileInfo,
                                             const StreamkBaseBlockRes& baseBlockInit, bool& isSmallShapeAdjustValid,
                                             bool)
{
    StreamkBaseBlockRes baseBlockTemp = baseBlockInit;
    uint64_t baseMAlignNum, baseNAlignNum, baseKAlignNum;
    AdjustBasicBlockInit(inputParams, baseMAlignNum, baseNAlignNum, baseKAlignNum);

    baseKAlignNum = std::min(baseKAlignNum, inputParams.kSize);
    uint64_t mMaxtile = MathUtil::CeilDivision(inputParams.mSize, baseMAlignNum);
    uint64_t nMaxtile = MathUtil::CeilDivision(inputParams.nSize, baseNAlignNum);
    uint64_t tempBaseM = baseMAlignNum;
    uint64_t tempBaseN = baseNAlignNum;
    bool optimalFound = false;
    uint64_t oriBlock = ops::CeilDiv(inputParams.mSize, baseBlockInit.baseM) *
                        ops::CeilDiv(inputParams.nSize, baseBlockInit.baseN);
    if (mMaxtile == 1UL || nMaxtile == 1UL) {
        // 当M或者N方向上最多只能用1core的场景下，另一个方向尽可能用满所有核
        tempBaseM = mMaxtile == 1UL ?
                        baseMAlignNum :
                        std::max(baseMAlignNum, ops::CeilAlign(static_cast<uint64_t>(MathUtil::CeilDivision(
                                                                   inputParams.mSize, compileInfo.aicNum)),
                                                               baseMAlignNum));
        tempBaseN = nMaxtile == 1UL ?
                        baseNAlignNum :
                        std::max(baseNAlignNum, ops::CeilAlign(static_cast<uint64_t>(MathUtil::CeilDivision(
                                                                   inputParams.nSize, compileInfo.aicNum)),
                                                               baseNAlignNum));
        optimalFound = true;
    } else if (mMaxtile * nMaxtile >= oriBlock) {
        uint64_t maxUsedCore = ops::CeilDiv(inputParams.mSize, tempBaseM) * ops::CeilDiv(inputParams.nSize, tempBaseN);
        uint64_t iterMSplite = std::min(mMaxtile, static_cast<uint64_t>(compileInfo.aicNum));
        uint64_t iterNSplite = std::min(nMaxtile, static_cast<uint64_t>(compileInfo.aicNum));
        uint64_t maxDiff = UINT64_MAX;
        // 遍历所有可能的切分方案
        for (uint64_t mFactor = 1UL; mFactor <= iterMSplite; ++mFactor) {
            for (uint64_t nFactor = 1UL; nFactor <= iterNSplite; ++nFactor) {
                uint64_t tempMBase = mFactor * baseMAlignNum;
                uint64_t tempNBase = nFactor * baseNAlignNum;
                uint64_t usedCore = ops::CeilDiv(inputParams.mSize, tempMBase) *
                                    ops::CeilDiv(inputParams.nSize, tempNBase);
                uint64_t diff = (tempMBase >= tempNBase) ? tempMBase - tempNBase : tempNBase - tempMBase;
                uint64_t kValueMax = GetShapeWithDataType(compileInfo.l0aSize / DB_SIZE, inputParams.aDtype) /
                                     std::max(tempMBase, tempNBase);
                if (usedCore > compileInfo.aicNum) {
                    continue;
                }
                if ((usedCore > maxUsedCore || (usedCore == maxUsedCore && diff < maxDiff)) &&
                    kValueMax >= baseKAlignNum) {
                    maxUsedCore = usedCore;
                    maxDiff = diff;
                    tempBaseM = tempMBase;
                    tempBaseN = tempNBase;
                    optimalFound = true;
                }
            }
        }
    } else {
        return baseBlockTemp;
    }
    uint64_t kValueAlign = ops::CeilAlign(static_cast<uint64_t>(inputParams.kSize), baseKAlignNum);
    uint64_t kValueMax = GetShapeWithDataType(compileInfo.l0aSize / DB_SIZE, inputParams.aDtype) /
                         std::max(tempBaseM, tempBaseN);
    if (kValueMax >= baseKAlignNum && optimalFound) {
        baseBlockTemp.baseM = tempBaseM;
        baseBlockTemp.baseN = tempBaseN;
        kValueMax = ops::FloorAlign(kValueMax, baseKAlignNum);
        baseBlockTemp.baseK = std::min(kValueAlign, kValueMax);
        baseBlockTemp.baseK = baseBlockTemp.baseK > BASEK_LIMIT ? baseBlockTemp.baseK / NUM_HALF : baseBlockTemp.baseK;
        uint64_t maxAlignSize = std::max(GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams.aDtype),
                                         GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams.bDtype));
        baseBlockTemp.baseK = ops::CeilAlign(baseBlockTemp.baseK, maxAlignSize);
        isSmallShapeAdjustValid = true;
    }
    return baseBlockTemp;
}

using AdjustBasicBlockFunc = StreamkBaseBlockRes (*)(const QuantBatchMatmulInfo&, const QuantBatchMatmulV3CompileInfo&,
                                                     const StreamkBaseBlockRes&, bool&, bool);

const static std::map<SocVersion, AdjustBasicBlockFunc> AdjustBasicBlockFuncMap = {
    {SocVersion::ASCEND910_95, AdjustBasicBlock91095},
    {SocVersion::ASCEND960DT, AdjustBasicBlock91096},
    {SocVersion::ASCEND960PR, AdjustBasicBlock91096},
    {SocVersion::RESERVED_VERSION, AdjustBasicBlockMmadS8S4}};
} // namespace

namespace optiling {

StreamkBaseBlockCalculator::StreamkBaseBlockCalculator(const QuantBatchMatmulInfo& inputInfo,
                                                       const QuantBatchMatmulV3CompileInfo& compileInfo,
                                                       fe::PlatFormInfos* platformInfo)
    : inputParams_(inputInfo),    // 初始化引用成员
      compileInfo_(compileInfo),  // 初始化引用成员
      platformInfo_(platformInfo) // 初始化引用成员
{
    // 构造函数体
}

bool StreamkBaseBlockCalculator::Compute(StreamkBaseBlockMode mode)
{
    if (mode == StreamkBaseBlockMode::LOAD_BALANCE_MODE) {
        return ComputeBaseBlockLoadBalance();
    } else if (mode == StreamkBaseBlockMode::STREAMK_MODE) {
        return ComputeBaseBlockStreamk();
    } else if (mode == StreamkBaseBlockMode::A8W4_MODE) {
        return ComputeBasicBlockA8W4();
    } else {
        return ComputeBaseBlockDefualt();
    }
}

bool StreamkBaseBlockCalculator::GetSocSpecAdjustBalanceInfo(SocSpecifyParams& outInfo) const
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

    outInfo.freq = StrToIntWithDefault(freqStr, DEFAULT_FREQ_V120) / static_cast<double>(GHZ_TO_MHZ);
    outInfo.hbmBw = outInfo.freq * StrToIntWithDefault(coreCntStr, DEFAULT_CORE_CNT) *
                    StrToIntWithDefault(ddrRateStr, DEFAULT_DDR_RATE) / KB_SIZE;
    outInfo.l2Bw = outInfo.freq * StrToIntWithDefault(coreCntStr, DEFAULT_CORE_CNT) *
                   StrToIntWithDefault(l2RateStr, DEFAULT_L2_RATE) / KB_SIZE;

    if (compileInfo_.socVersion == SocVersion::ASCEND960PR &&
        (inputParams_.isHif4PerGroup || (inputParams_.isMxPerGroup && inputParams_.aDtype == ge::DT_FLOAT4_E2M1))) {
        outInfo.mmadFracN *= COMPUTE_POWER_DOUBLE;
    }

    outInfo.CalSingleCoreComputePower();
    return true;
}

StreamkBaseBlockRes StreamkBaseBlockCalculator::ComputeBaseBlockPlain()
{
    StreamkBaseBlockRes curBaseBlock;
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
    uint64_t baseMax = ops::FloorDiv(compileInfo_.l0cSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256) * DATA_SIZE_L0C);

    curBaseBlock.baseM = std::min(inputParams_.mSize, inputParams_.mSize > inputParams_.nSize ?
                                                          baseMax :
                                                          static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    curBaseBlock.baseM = ops::CeilAlign(curBaseBlock.baseM, GetBaseMAlignUnit());

    curBaseBlock.baseN = std::min(inputParams_.nSize, inputParams_.mSize > inputParams_.nSize ?
                                                          static_cast<uint64_t>(BASIC_BLOCK_SIZE_256) :
                                                          baseMax);
    curBaseBlock.baseN = ops::CeilAlign(curBaseBlock.baseN, GetBaseNAlignUnit());

    uint64_t baseKDefaultSize = static_cast<uint64_t>(GetShapeWithDataType(BASIC_BLOCK_SIZE_128, inputParams_.aDtype));
    curBaseBlock.baseK = ops::CeilAlign(std::min(baseKDefaultSize, inputParams_.kSize), GetBaseKAlignUnit());

    if (!(inputParams_.transA && !inputParams_.transB) && compileInfo_.l0cSize == SPLITMN_LOC_SIZE) {
        if (GetSizeWithDataType(curBaseBlock.baseM * curBaseBlock.baseK, inputParams_.aDtype) >
            compileInfo_.l0aSize / DB_SIZE) {
            curBaseBlock.baseM = curBaseBlock.baseM / DB_SIZE;
        }

        if (GetSizeWithDataType(curBaseBlock.baseN * curBaseBlock.baseK, inputParams_.bDtype) >
            compileInfo_.l0bSize / DB_SIZE) {
            curBaseBlock.baseN = curBaseBlock.baseN / DB_SIZE;
        }
    }

    return curBaseBlock;
}

bool StreamkBaseBlockCalculator::ComputeBaseBlockDefualt()
{
    StreamkBaseBlockRes baseBlockInit = ComputeBaseBlockPlain();
    baseBlockRes_ = baseBlockInit;
    return RearrangeBasicBlock(baseBlockInit);
}

bool StreamkBaseBlockCalculator::RearrangeBasicBlock(StreamkBaseBlockRes baseBlockInit)
{
    // 是否按小shape 逻辑调整, 这部分也放在外部调用
    uint64_t oriBlock = GetBatchCoreCnt() * ops::CeilDiv(inputParams_.mSize, baseBlockInit.baseM) *
                        ops::CeilDiv(inputParams_.nSize, baseBlockInit.baseN);
    bool isSmallBlock = oriBlock < compileInfo_.aicNum;
    if (isSmallBlock) {
        StreamkBaseBlockRes adjustedBaseBlock = AdjustBasicBlock(baseBlockInit);

        if (isSmallShapeAdjustValid_) {
            useTailWinLogic_ = false;
            OP_TILING_CHECK(
                adjustedBaseBlock.baseM == 0UL || adjustedBaseBlock.baseN == 0UL || adjustedBaseBlock.baseK == 0UL,
                CUBE_INNER_ERR_REPORT(
                    inputParams_.opName,
                    "BaseM, baseN and baseK should be greater than 0, but baseM: %lu, baseN: %lu, baseK: %lu,",
                    adjustedBaseBlock.baseM, adjustedBaseBlock.baseN, adjustedBaseBlock.baseK),
                return false);
            baseBlockRes_ = adjustedBaseBlock;
        }
    }
    return true;
}
StreamkBaseBlockRes StreamkBaseBlockCalculator::AdjustBasicBlock(const StreamkBaseBlockRes& baseBlockInit)
{
    auto iter = (AdjustBasicBlockFuncMap.find(compileInfo_.socVersion) == AdjustBasicBlockFuncMap.end()) ?
                    AdjustBasicBlockDefault :
                    AdjustBasicBlockFuncMap.at(compileInfo_.socVersion);
    return iter(inputParams_, compileInfo_, baseBlockInit, isSmallShapeAdjustValid_, isUsingBasicApi_);
}

double StreamkBaseBlockCalculator::CalBalanceRate(uint64_t baseM, uint64_t baseN) const
{
    uint64_t singleCoreMaxRound = MathUtil::CeilDivision(
        MathUtil::CeilDivision(inputParams_.mSize, baseM) * MathUtil::CeilDivision(inputParams_.nSize, baseN),
        compileInfo_.aicNum);
    return static_cast<double>(inputParams_.mSize) * inputParams_.nSize / compileInfo_.aicNum /
           (singleCoreMaxRound * baseM * baseN);
}

bool StreamkBaseBlockCalculator::ComputeBaseBlockLoadBalance()
{
    if (compileInfo_.socVersion != SocVersion::ASCEND960DT && compileInfo_.socVersion != SocVersion::ASCEND960PR) {
        OP_LOGE(inputParams_.opName, "ComputeBaseBlockLoadBalance isn't supported on this platform.");
        return false;
    }

    StreamkBaseBlockRes baseBlockInit = ComputeBaseBlockPlain();
    if (inputParams_.isPertoken && baseBlockInit.baseM * baseBlockInit.baseN > BASIC_BLOCK_LIMIT_ONE_VECTOR) {
        baseBlockInit.baseM = MAX_BASEM_ONE_VECTOR;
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
    uint64_t baseMAlign = GetBaseMAlignUnit();
    uint64_t baseNAlign = GetBaseNAlignUnit();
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
    socSpecAdjustBalanceInfo.CalSingleCoreComputePower();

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
                baseBlockInit.baseM = ops::CeilAlign(curBaseM, GetBaseMAlignUnit());
                baseBlockInit.baseN = ops::CeilAlign(curBaseN, GetBaseNAlignUnit());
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

bool StreamkBaseBlockCalculator::IsBalanceAFullLoad(uint64_t baseM, uint64_t baseN) const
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
    return singleCoreASize <= compileInfo_.l1Size / AFULLLOAD_SINGBLE_CORE_A_SCALER && mBlockCnt <= nBlockCnt &&
           (mBlockCnt * nBlockCnt <= compileInfo_.aicNum ||
            (mBlockCnt <= winShortEdge && compileInfo_.aicNum % mBlockCnt == 0));
}

bool StreamkBaseBlockCalculator::IsDoubleEqual(double a, double b) const
{
    double diff = a - b;
    return diff > -DOUBLE_EQUAL_EPS && diff < DOUBLE_EQUAL_EPS;
}

void StreamkBaseBlockCalculator::GetBaseK(StreamkBaseBlockRes& baseBlockTemp)
{
    uint64_t baseMax = std::max(baseBlockTemp.baseM, baseBlockTemp.baseN);
    uint64_t baseMin = std::min(baseBlockTemp.baseM, baseBlockTemp.baseN);

    uint64_t kValueAlign = ops::CeilAlign(
        static_cast<uint64_t>(inputParams_.kSize),
        inputParams_.isMxPerGroup ? MXFP_DIVISOR_SIZE : GetShapeWithDataType(32UL, inputParams_.aDtype));
    uint64_t maxBaseK = GetShapeWithDataType(
        compileInfo_.l0aSize / DB_SIZE / std::max(baseBlockTemp.baseM, baseBlockTemp.baseN), inputParams_.aDtype);

    if (baseMax > BASIC_BLOCK_SIZE_256 && compileInfo_.l0cSize == SPLITMN_LOC_SIZE) {
        uint64_t maxSplitedBase = ops::CeilDiv(ops::CeilDiv(baseMax, CUBE_BLOCK), MAX_SPLITNM_NUM) * CUBE_BLOCK;
        maxBaseK = GetShapeWithDataType(compileInfo_.l0aSize / DB_SIZE / std::max(maxSplitedBase, baseMin),
                                        inputParams_.aDtype);
    }

    if (kValueAlign <= maxBaseK) {
        kValueAlign = kValueAlign > BASEK_LIMIT ? kValueAlign / NUM_HALF : kValueAlign;
        baseBlockTemp.baseK = ops::CeilAlign(kValueAlign, inputParams_.isMxPerGroup ?
                                                              MXFP_DIVISOR_SIZE :
                                                              GetShapeWithDataType(32UL, inputParams_.aDtype));
        return;
    }

    if (inputParams_.transA && !inputParams_.transB) {
        maxBaseK = maxBaseK > BASEK_LIMIT ? maxBaseK / NUM_HALF : maxBaseK;
        baseBlockTemp.baseK = ops::FloorAlign(
            maxBaseK, inputParams_.isMxPerGroup ? MXFP_DIVISOR_SIZE : GetShapeWithDataType(32UL, inputParams_.aDtype));
        return;
    }

    if (GetSizeWithDataType(maxBaseK, inputParams_.aDtype) >= BASIC_BLOCK_SIZE_256) {
        baseBlockTemp.baseK = ops::FloorAlign(
            maxBaseK, GetShapeWithDataType(static_cast<uint64_t>(BASIC_BLOCK_SIZE_256), inputParams_.aDtype));
        baseBlockTemp.baseK = baseBlockTemp.baseK > BASEK_LIMIT ? baseBlockTemp.baseK / NUM_HALF : baseBlockTemp.baseK;
        return;
    }

    for (uint64_t baseK : baseKCandidate) {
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

bool StreamkBaseBlockCalculator::IsBaseK64Aligned(const ge::DataType dtype) const
{
    if (inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 || dtype == ge::DT_INT4 || dtype == ge::DT_HIFLOAT4) {
        return true;
    }
    return false;
}

bool StreamkBaseBlockCalculator::CheckBaseDimNum(const StreamkBaseBlockRes& baseBlockTemp) const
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

bool StreamkBaseBlockCalculator::IsMxKOdd() const
{
    return inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 &&
           ops::CeilDiv(inputParams_.kSize, MX_GROUP_SIZE) % MXFP_MULTI_BASE_SIZE != 0;
}

bool StreamkBaseBlockCalculator::IsMxBackwardTrans() const
{
    return inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0 && (inputParams_.transA || !inputParams_.transB);
}

uint32_t StreamkBaseBlockCalculator::CalShortWinLen() const
{
    float sqtrNum = std::sqrt(compileInfo_.aicNum * 1.0f);
    for (uint32_t i = std::floor(sqtrNum); i >= 1; i--) {
        if (compileInfo_.aicNum % i == 0) {
            return i;
        }
    }
    return uint32_t(1);
}

uint64_t StreamkBaseBlockCalculator::CalMaxBasicBlockLimited(uint64_t shapeSize, uint64_t alignUnit,
                                                             uint64_t l0BufferSize, bool isSplite) const
{
    // BufferSize限制
    uint64_t minKL0 = 128UL;
    uint64_t maxBaseMNWithL0C = compileInfo_.l0cSize / sizeof(int32_t) / CUBE_BLOCK;
    uint64_t maxBaseBlock = std::min(l0BufferSize / DB_SIZE / minKL0, maxBaseMNWithL0C);

    // k内轴限制，k轴内轴需对齐256Byte
    uint64_t maxBaseMNWithKInner = compileInfo_.l1Size / DB_SIZE / DB_SIZE /
                                   static_cast<uint64_t>(BASIC_BLOCK_SIZE_256);
    maxBaseBlock = !inputParams_.transA || inputParams_.transB ? std::min(maxBaseBlock, maxBaseMNWithKInner) :
                                                                 maxBaseBlock;

    if (isSplite && compileInfo_.l0cSize == SPLITMN_LOC_SIZE) {
        maxBaseBlock = std::min(l0BufferSize / minKL0, maxBaseMNWithL0C);
    }

    // 由输入Shape限制更新
    maxBaseBlock = std::min(ops::CeilAlign(shapeSize, CUBE_BLOCK), ops::FloorAlign(maxBaseBlock, alignUnit));
    return maxBaseBlock;
}

uint64_t StreamkBaseBlockCalculator::AdjustBaseBlockToFitL0AForK(StreamkBaseBlockRes& baseBlockInit,
                                                                 uint64_t& skSingleCoreK, uint64_t baseKAlignNum,
                                                                 uint64_t baseMAlignNum, uint64_t baseNAlignNum)
{
    uint64_t l0aPerK = compileInfo_.l0aSize / DB_SIZE / baseKAlignNum;
    baseBlockInit.baseM = std::min(ops::FloorAlign(l0aPerK, baseMAlignNum), baseBlockInit.baseM);
    baseBlockInit.baseN = std::min(ops::FloorAlign(l0aPerK, baseNAlignNum), baseBlockInit.baseN);
    uint64_t baseKValueMax = ops::FloorAlign(
        compileInfo_.l0aSize / DB_SIZE /
            GetSizeWithDataType(std::max(baseBlockInit.baseM, baseBlockInit.baseN), inputParams_.aDtype),
        baseKAlignNum);
    uint64_t mCnt = MathUtil::CeilDivision(inputParams_.mSize, baseBlockInit.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(inputParams_.nSize, baseBlockInit.baseN);
    uint64_t totalCnt = mCnt * nCnt;
    uint64_t kCnt = ops::FloorDiv(static_cast<uint64_t>(compileInfo_.aicNum), totalCnt);
    skSingleCoreK = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.kSize, kCnt), baseKAlignNum);
    return baseKValueMax;
}

bool StreamkBaseBlockCalculator::ComputeBaseBlockStreamk()
{
    if (!inputParams_.isMxPerGroup && !inputParams_.isHif4PerGroup && !inputParams_.isPerTensor &&
        !inputParams_.isDoubleScale) {
        OP_LOGD(inputParams_.opName, "ComputeBaseBlockStreamk isn't supported on this quantmode.");
        return false;
    }

    uint64_t baseKAlignNum = GetBaseKAlignUnit();
    uint64_t baseMAlignNum = GetBaseMAlignUnit();
    uint64_t baseNAlignNum = GetBaseNAlignUnit();
    uint64_t baseMax = ops::FloorAlign(
        std::min(compileInfo_.l0cSize, compileInfo_.ubSize) / (BASIC_BLOCK_SIZE_256 * DATA_SIZE_L0C),
        GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype));

    StreamkBaseBlockRes baseBlockInit;

    baseBlockInit.baseM = std::min(
        inputParams_.mSize,
        static_cast<uint64_t>(inputParams_.mSize >= inputParams_.nSize ? baseMax : BASIC_BLOCK_SIZE_256));
    baseBlockInit.baseM = ops::CeilAlign(baseBlockInit.baseM, GetBaseMAlignUnit());
    baseBlockInit.baseN = std::min(
        inputParams_.nSize,
        static_cast<uint64_t>(inputParams_.mSize < inputParams_.nSize ? baseMax : BASIC_BLOCK_SIZE_256));
    baseBlockInit.baseN = ops::CeilAlign(baseBlockInit.baseN, GetBaseNAlignUnit());

    uint64_t mCnt = MathUtil::CeilDivision(inputParams_.mSize, baseBlockInit.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(inputParams_.nSize, baseBlockInit.baseN);
    uint64_t totalCnt = mCnt * nCnt;

    uint64_t skSingleCoreK = inputParams_.kSize;
    uint64_t kCnt = 1UL;
    if (totalCnt % compileInfo_.aicNum == 0) {
        //  m,n 分核数刚好共所有核计算整轮。
        OP_LOGD(inputParams_.opName, "ComputeBaseBlockStreamk isn't suitable on this case.");
        return false;
    }

    if (totalCnt <= compileInfo_.aicNum / NUM_HALF) {
        if (mCnt > compileInfo_.aicNum / NUM_THREE && mCnt < compileInfo_.aicNum / NUM_HALF) {
            mCnt = compileInfo_.aicNum / NUM_HALF;
        }

        if (nCnt > compileInfo_.aicNum / NUM_THREE && nCnt < compileInfo_.aicNum / NUM_HALF) {
            nCnt = compileInfo_.aicNum / NUM_HALF;
        }
    }
    totalCnt = mCnt * nCnt;
    baseBlockInit.baseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, mCnt), baseMAlignNum);
    baseBlockInit.baseN = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.nSize, nCnt), baseNAlignNum);
    kCnt = ops::FloorDiv(static_cast<uint64_t>(compileInfo_.aicNum), totalCnt % compileInfo_.aicNum);
    skSingleCoreK = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.kSize, kCnt), baseKAlignNum);

    // 当min(l0c,ub)>256KB时 baseMax初始值可能大于256，K内轴有baseK 128对齐的限制，会导致下边ops::FloorAlign得到值为0
    uint64_t baseKValueMax = ops::FloorAlign(
        compileInfo_.l0aSize / DB_SIZE /
            GetSizeWithDataType(std::max(baseBlockInit.baseM, baseBlockInit.baseN), inputParams_.aDtype),
        baseKAlignNum);
    // 当MN方向分块数未占满半数核时，对不足半核的mCnt/nCnt向上取整至半核，再用剩余核均分K方向并重算baseM/baseN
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
    baseBlockInit.kCnt = kCnt;
    baseBlockInit.skSingleCoreK = skSingleCoreK;
    baseBlockRes_ = baseBlockInit;
    return true;
}

bool StreamkBaseBlockCalculator::ComputeBasicBlockA8W4()
{
    StreamkBaseBlockRes baseBlockInit = ComputeBaseBlockPlain();
    uint64_t basicBlockSizeA = static_cast<uint64_t>(BASIC_BLOCK_SIZE_128);
    uint64_t basicBlockSizeB = static_cast<uint64_t>(BASIC_BLOCK_SIZE_128);
    if (compileInfo_.l0aSize / DB_SIZE / baseBlockInit.baseM >= static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) {
        basicBlockSizeA = static_cast<uint64_t>(BASIC_BLOCK_SIZE_256);
    }
    if (compileInfo_.l0bSize / DB_SIZE / baseBlockInit.baseN >= static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) {
        basicBlockSizeB = static_cast<uint64_t>(BASIC_BLOCK_SIZE_256);
    }
    uint64_t minBaseK = std::min(std::min(GetShapeWithDataType(basicBlockSizeA, inputParams_.aDtype),
                                          GetShapeWithDataType(basicBlockSizeB, inputParams_.bDtype)),
                                 inputParams_.kSize);
    uint64_t maxAlignSize = std::max(GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype),
                                     GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.bDtype));
    baseBlockInit.baseK = ops::CeilAlign(minBaseK, maxAlignSize);
    return RearrangeBasicBlock(baseBlockInit);
}

uint64_t StreamkBaseBlockCalculator::GetBaseMAlignUnit() const
{ // M 为外轴时，baseM需要16对齐；M为内轴时，baseM需要32B对齐
    return !inputParams_.transA ? CUBE_BLOCK : GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype);
}

uint64_t StreamkBaseBlockCalculator::GetBaseNAlignUnit() const
{ // N 为外轴时，baseN需16对齐，N为内轴时，baseN 需32B对齐
    return inputParams_.transB ? CUBE_BLOCK : GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.bDtype);
}

uint64_t StreamkBaseBlockCalculator::GetBaseKAlignUnit() const
{
    uint64_t baseKAlignNum;
    if (!inputParams_.transA || inputParams_.transB) {
        baseKAlignNum = GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.aDtype);
    } else if (inputParams_.isMxPerGroup || inputParams_.isHif4PerGroup) {
        baseKAlignNum = GetShapeWithDataType(MXFP_DIVISOR_SIZE, inputParams_.aDtype);
    } else {
        baseKAlignNum = GetShapeWithDataType(BASIC_BLOCK_SIZE_32, inputParams_.aDtype);
    }

    return baseKAlignNum;
}

} // namespace optiling

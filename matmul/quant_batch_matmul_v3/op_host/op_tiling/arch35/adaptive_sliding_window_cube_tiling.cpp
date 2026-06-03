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
 * \file adaptive_sliding_window_cube_tiling.cpp
 * \brief
 */
#include <vector>

#include "common/op_host/op_tiling/tiling_type.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_sliding_window_cube_tiling.h"
#include "base_block_calculator.h"
#include "l1_tiling_data_calculator.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

// NpuArch::DAV_RESV 负载均衡相关
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "platform/platform_infos_def.h"

namespace {
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t DATA_SIZE_L0C = 4;
constexpr uint32_t NUM_HALF = 2;
constexpr uint64_t MIN_CARRY_DATA_SIZE_32K = 32 * 1024UL;
constexpr uint64_t FULL_LOAD_DATA_SIZE_64K = 64 * 1024UL;
constexpr uint64_t CACHE_LINE_512B = 512UL;
constexpr uint32_t MAX_STEPK_With_BL1_FULL = 8U;

// NpuArch::DAV_RESV 负载均衡相关
constexpr uint64_t BASIC_BLOCK_SIZE_16 = 16UL;
constexpr uint64_t BASIC_BLOCK_SIZE_64 = 64UL;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;

constexpr uint64_t BASIC_BLOCK_K_512_BYTE = 512UL;
constexpr uint64_t BASIC_BLOCK_K_256_BYTE = 256UL;
constexpr uint64_t BASIC_BLOCK_K_128_BYTE = 128UL;
constexpr uint64_t DATA_SIZE_FP32_OR_INT32 = 4UL;
constexpr uint64_t NUM_EIGHT = 8UL;
constexpr uint64_t L1_SINGLE_SIZE_LIMIT = 48 * 1024UL;
constexpr uint64_t MIN_TAIL_BLOCK_SIZE = 1024;
constexpr uint64_t THOUSAND_NUM_BALANCE = 1000;
constexpr double CUBE_BOUND_RATIO = 0.85;
constexpr double EPSILON = 1e-9;
constexpr uint64_t TMP_32 = 32UL; // 临时用于k对齐，a8w4场景待适配

const std::vector<int32_t> supportedNpuArch = {
    static_cast<int32_t>(NpuArch::DAV_3510), static_cast<int32_t>(NpuArch::DAV_RESV)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::CUBE_ASW;
} // namespace

namespace optiling {

AdaptiveSlidingWindowCubeTiling::AdaptiveSlidingWindowCubeTiling(gert::TilingContext* context)
    : AdaptiveSlidingWindowTiling(context)
{
    Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
}

AdaptiveSlidingWindowCubeTiling::AdaptiveSlidingWindowCubeTiling(
    gert::TilingContext* context, DequantBmm::QuantBatchMatmulV3TilingDataParams* out)
    : AdaptiveSlidingWindowTiling(context, out)
{
    Reset();
    InitCompileInfo();
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
}

bool AdaptiveSlidingWindowCubeTiling::IsCapable()
{
    bool isCubePerTensor =
        inputParams_.isPerTensor &&
        ((inputParams_.aDtype == ge::DT_INT8 && inputParams_.biasDtype == ge::DT_INT32 && !inputParams_.isPertoken) ||
         ((inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2 ||
           inputParams_.aDtype == ge::DT_HIFLOAT8) &&
          inputParams_.scaleDtype == ge::DT_UINT64));
    bool isCubePerChannel =
        inputParams_.isPerChannel && (inputParams_.scaleDtype == ge::DT_UINT64 ||
                                      inputParams_.scaleDtype == ge::DT_INT64 || inputParams_.cDtype == ge::DT_INT32);
    bool isFp8OrHif8TTBiasMix = IsFp8OrHif8TTFloatBiasMix();
    return compileInfo_.supportMmadS8S4 ||
           (!isFp8OrHif8TTBiasMix &&
            ((inputParams_.isDoubleScale && !inputParams_.isPerChannel) || isCubePerTensor || isCubePerChannel) &&
            inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ);
}

bool AdaptiveSlidingWindowCubeTiling::CalcBasicBlock()
{
    // // 当compileInfo_.supportMmadS8S4为true时，使用负载均衡策略
    // const char* enableQbmmv3BalanceStr = std::getenv("ENABLE_QBMMV3_BALANCE");
    // bool enableQbmmv3Balance = compileInfo_.supportMmadS8S4 && enableQbmmv3BalanceStr != nullptr &&
    //                            strcmp(enableQbmmv3BalanceStr, "True") == 0;
    
    // // 负载均衡 计算baseM baseN baseK useTailWinLogic默认开启
    // if (enableQbmmv3Balance) {
    //     GetRebalanceBlock();
    //     return true;
    // }

    BaseBlockMode mode = compileInfo_.supportMmadS8S4 ? BaseBlockMode::MMAD_S8S4 : BaseBlockMode::DEFAULT;
    BaseBlockCalculator calculator(inputParams_, compileInfo_, GetBatchCoreCnt());
    if (!calculator.Compute(mode)) {
        return false;
    }
    const BaseBlockRes& baseBlockRes = calculator.GetOutput();
    adaptiveWin_.baseM = baseBlockRes.baseM;
    adaptiveWin_.baseN = baseBlockRes.baseN;
    adaptiveWin_.baseK = baseBlockRes.baseK;
    adaptiveWin_.useTailWinLogic = baseBlockRes.useTailWinLogic;
    return true;
}

bool AdaptiveSlidingWindowCubeTiling::CalL1Tiling()
{
    basicTiling_.usedCoreNum = CalUsedCoreNum();
    OP_LOGD(inputParams_.opName, "CoreNum: %u", basicTiling_.usedCoreNum);
    basicTiling_.baseM = adaptiveWin_.baseM;
    basicTiling_.baseN = adaptiveWin_.baseN;
    basicTiling_.baseK = adaptiveWin_.baseK;

    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;
    basicTiling_.singleCoreM = std::min(inputParams_.mSize, static_cast<uint64_t>(basicTiling_.baseM));
    basicTiling_.singleCoreN = std::min(inputParams_.nSize, static_cast<uint64_t>(basicTiling_.baseN));
    basicTiling_.singleCoreK = inputParams_.kSize;

    basicTiling_.iterateOrder = 0U;
    basicTiling_.dbL0c =
        ((basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <= aicoreParams_.l0cSize) &&
         CheckBiasAndScale(basicTiling_.baseN, DB_SIZE)) ?
            DB_SIZE :
            1U;

    switch (compileInfo_.npuArch) {
        case NpuArch::DAV_3510:
            return CalL1Tiling3510();
        case NpuArch::DAV_RESV:
            return CalL1TilingMmadS8S4();
        default:
            OP_LOGE(inputParams_.opName, "Failed to find the CalL1Tiling function for the current NPU architecture.");
            return false;
    }
}

bool AdaptiveSlidingWindowCubeTiling::CalL1Tiling3510()
{
    L1TilingMode mode = isAFullLoad_ ? L1TilingMode::A_L1_FULL_LOAD : L1TilingMode::DEFAULT;
    L1TilingDataCalculator l1Calculator(
        inputParams_, compileInfo_, basicTiling_.baseM, basicTiling_.baseN, basicTiling_.baseK);
    if (!l1Calculator.Compute(mode)) {
        return false;
    }
    const L1TilingData& l1TilingData = l1Calculator.GetOutput();
    basicTiling_.depthA1 = static_cast<uint32_t>(l1TilingData.depthKa_);
    basicTiling_.depthB1 = static_cast<uint32_t>(l1TilingData.depthKb_);
    basicTiling_.stepKa = static_cast<uint32_t>(l1TilingData.stepKa_);
    basicTiling_.stepKb = static_cast<uint32_t>(l1TilingData.stepKb_);
    return true;
}

bool AdaptiveSlidingWindowCubeTiling::CalL1TilingMmadS8S4()
{
    if (!IsCalL1TilingDepth4MmadS8S4()) {
        return CalL1Tiling3510();
    }
    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    if (inputParams_.cDtype == ge::DT_INT32) {
        scaleDtypeSize = 0;
    }
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0UL;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? basicTiling_.baseN * scaleDtypeSize : 0UL;
    OP_TILING_CHECK(
        aicoreParams_.l1Size < singleCoreBiasSize ||
            aicoreParams_.l1Size - singleCoreBiasSize < singleCoreScaleSize,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "L1 size is insufficient after reserving bias and scale. L1Size: %lu, BiasSize: %lu, ScaleSize: %lu.",
            aicoreParams_.l1Size, singleCoreBiasSize, singleCoreScaleSize),
        return false);
    uint64_t leftL1Size = aicoreParams_.l1Size - singleCoreBiasSize - singleCoreScaleSize;
    CalL1TilingDepth4MmadS8S4(leftL1Size);
    return true;
}

bool AdaptiveSlidingWindowCubeTiling::IsCalL1TilingDepth4MmadS8S4() const
{
    bool a8w8Flag = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT8;
    bool a8w4Flag = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT4;
    bool a4w4Flag = inputParams_.aDtype == ge::DT_INT4 && inputParams_.bDtype == ge::DT_INT4;
    bool quantModeSupport = inputParams_.isPerChannel || inputParams_.isPerTensor;
    return compileInfo_.supportMmadS8S4 && (a8w8Flag || a8w4Flag || a4w4Flag) && quantModeSupport;
}

void AdaptiveSlidingWindowCubeTiling::UpdateAFullLoadStatus()
{
    if (inputParams_.batchA != 1UL || IsMxKOdd() || IsMxBackwardTrans() || isTilingOut_ || inputParams_.isPerBlock ||
        inputParams_.cDtype == ge::DT_INT32) {
        isAFullLoad_ = false;
        return;
    }
    uint64_t realBaseMSize = compileInfo_.supportMmadS8S4 || adaptiveWin_.mBaseTailSplitCnt == 1UL ?
                                 adaptiveWin_.baseM :
                                 adaptiveWin_.mTailMain;
    singleCoreASizeWithFullLoad_ =
        realBaseMSize *
        (inputParams_.transA ?
             GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.aDtype) :
             ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype), CUBE_REDUCE_BLOCK));
    constexpr uint64_t A_L1_LOAD_THRESHOLD = 256 * 1024UL;
    bool blockCntCmp = (adaptiveWin_.mBlockCnt <= adaptiveWin_.nBlockCnt);
    if (compileInfo_.supportMmadS8S4) {
        blockCntCmp = true;
    }
    isAFullLoad_ =
        singleCoreASizeWithFullLoad_ <= A_L1_LOAD_THRESHOLD && blockCntCmp &&
        (((adaptiveWin_.mBlockCnt == 1UL || adaptiveWin_.mBlockCnt == 2UL || adaptiveWin_.mBlockCnt == 4UL) &&
          aicoreParams_.aicNum >= adaptiveWin_.mBlockCnt && aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0) ||
         adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum);
    if (isAFullLoad_ && adaptiveWin_.baseM != realBaseMSize) {
        adaptiveWin_.baseM = realBaseMSize;
        adaptiveWin_.mBaseTailSplitCnt = 1UL;
        adaptiveWin_.mTailMain = 0UL;
    }
}

void AdaptiveSlidingWindowCubeTiling::UpdateBFullLoadStatus()
{
    if (!compileInfo_.supportMmadS8S4 || inputParams_.batchA != 1 || inputParams_.batchB != 1 ||
        inputParams_.aDtype != ge::DT_INT8 || inputParams_.bDtype != ge::DT_INT8 ||
        !(inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16) ||
        !(inputParams_.isPerTensor || inputParams_.isPerChannel) || isAFullLoad_ || isTilingOut_ ||
        inputParams_.cDtype == ge::DT_INT32) {
        isBFullLoad_ = false;
        return;
    }
    singleCoreBSizeWithFullLoad_ =
        adaptiveWin_.baseN *
        (inputParams_.transB ?
             ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype), CUBE_REDUCE_BLOCK) :
             GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.bDtype));

    isBFullLoad_ =
        singleCoreBSizeWithFullLoad_ <= aicoreParams_.l1Size / NUM_HALF &&
        adaptiveWin_.mBlockCnt > adaptiveWin_.nBlockCnt &&
        (((adaptiveWin_.nBlockCnt == 1UL || adaptiveWin_.nBlockCnt == 2UL || adaptiveWin_.nBlockCnt == 4UL) &&
          aicoreParams_.aicNum >= adaptiveWin_.nBlockCnt && aicoreParams_.aicNum % adaptiveWin_.nBlockCnt == 0) ||
         adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum);
}

void AdaptiveSlidingWindowCubeTiling::UpdateABFullLoadStatus()
{
    if (inputParams_.batchA != 1 || inputParams_.batchB != 1 || isTilingOut_ || inputParams_.isPerBlock ||
        !compileInfo_.supportMmadS8S4 || inputParams_.isPertoken || inputParams_.aDtype != ge::DT_INT8 ||
        !(inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16)) {
        isABFullLoad_ = false;
        return;
    }
    singleCoreASizeWithFullLoad_ =
        adaptiveWin_.baseM *
        (inputParams_.transA ?
             GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.aDtype) :
             ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype), CUBE_REDUCE_BLOCK));
    singleCoreBSizeWithFullLoad_ =
        adaptiveWin_.baseN *
        (inputParams_.transB ?
             ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype), CUBE_REDUCE_BLOCK) :
             GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.bDtype));

    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? adaptiveWin_.baseN * biasDtypeSize : 0UL;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? adaptiveWin_.baseN * scaleDtypeSize : 0UL;
    constexpr uint64_t AB_L1_SINGLE_LOAD_THRESHOLD = 64 * 1024UL;
    constexpr uint64_t AB_L1_BOTH_LOAD_THRESHOLD = 272 * 1024UL;
    bool hasEnoughL1 =
        aicoreParams_.l1Size >= singleCoreASizeWithFullLoad_ &&
        aicoreParams_.l1Size - singleCoreASizeWithFullLoad_ >= singleCoreBSizeWithFullLoad_ &&
        aicoreParams_.l1Size - singleCoreASizeWithFullLoad_ - singleCoreBSizeWithFullLoad_ >= singleCoreBiasSize &&
        aicoreParams_.l1Size - singleCoreASizeWithFullLoad_ - singleCoreBSizeWithFullLoad_ - singleCoreBiasSize >=
            singleCoreScaleSize;
    bool isABSizeInRange = AB_L1_BOTH_LOAD_THRESHOLD >= singleCoreASizeWithFullLoad_ &&
                           AB_L1_BOTH_LOAD_THRESHOLD - singleCoreASizeWithFullLoad_ >= singleCoreBSizeWithFullLoad_;

    isABFullLoad_ = hasEnoughL1 && adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum &&
                    (singleCoreASizeWithFullLoad_ <= AB_L1_SINGLE_LOAD_THRESHOLD ||
                     singleCoreBSizeWithFullLoad_ <= AB_L1_SINGLE_LOAD_THRESHOLD) &&
                    isABSizeInRange;
}

void AdaptiveSlidingWindowCubeTiling::AnalyseFullLoadInfo()
{
    UpdateABFullLoadStatus();
    if (isABFullLoad_) {
        adaptiveWin_.useTailWinLogic = false;
        return;
    }
    UpdateAFullLoadStatus();
    UpdateBFullLoadStatus();
}

void AdaptiveSlidingWindowCubeTiling::CalcTailRoundBasicBlockSplit()
{
    if (!adaptiveWin_.useTailWinLogic) {
        return;
    }
    if (isAFullLoad_) {
        CalcTailBasicBlockAfullLoad();
    } else if (isBFullLoad_) {
        CalcTailBasicBlockBfullLoad();
    } else if (compileInfo_.supportMmadS8S4) {
        CalcTailBasicBlock4MmadS8S4();
    } else {
        CalcTailBasicBlock();
    }
}

void AdaptiveSlidingWindowCubeTiling::CalcTailBasicBlockBfullLoad()
{
    adaptiveWin_.nTailTile = 1UL;

    uint64_t mTile = 1UL;
    constexpr uint64_t MIN_BASEN_PER_TILE = 16UL;

    if (adaptiveWin_.tailWinBlockCnt != 0UL) {
        while (CalUsedCoreNum((mTile + 1UL), adaptiveWin_.nTailTile) <= aicoreParams_.aicNum &&
               adaptiveWin_.baseM / (mTile + 1UL) >= MIN_BASEN_PER_TILE) {
            mTile += 1UL;
        }
    }
    adaptiveWin_.mTailTile = mTile;
}

void AdaptiveSlidingWindowCubeTiling::CalcTailBasicBlock4MmadS8S4()
{
    if (adaptiveWin_.tailWinBlockCnt == 0UL) {
        return;
    }

    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    auto& preSplitValid = adaptiveWin_.mTail >= adaptiveWin_.nTail ? mTile : nTile;
    auto& secSplitValid = adaptiveWin_.mTail >= adaptiveWin_.nTail ? nTile : mTile;
    while (CalUsedCoreNum(preSplit + 1UL, secSplit) <= aicoreParams_.aicNum) {
        preSplit += 1UL;
        preSplitValid = !IsInValidWeighNzTailSplit(preSplit, true) ? preSplit : preSplitValid;
        if (CalUsedCoreNum(preSplit, secSplit + 1UL) <= aicoreParams_.aicNum) {
            secSplit += 1UL;
            secSplitValid = !IsInValidWeighNzTailSplit(secSplit, false) ? secSplit : secSplitValid;
        }
    }
    adaptiveWin_.mTailTile = mTile;
    adaptiveWin_.nTailTile = nTile;
}

bool AdaptiveSlidingWindowCubeTiling::CheckL1Size(uint64_t leftL1Size, uint64_t tempStepKa, uint64_t tempStepKb) const
{
    uint64_t singleCoreASize =
        tempStepKa *
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * basicTiling_.baseK, inputParams_.aDtype) *
        DB_SIZE;
    uint64_t singleCoreBSize =
        tempStepKb *
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN) * basicTiling_.baseK, inputParams_.bDtype) *
        DB_SIZE;

    if (isAFullLoad_) {
        singleCoreASize = singleCoreASizeWithFullLoad_;
    } else if (isBFullLoad_) {
        singleCoreBSize = singleCoreBSizeWithFullLoad_;
    }
    return leftL1Size >= singleCoreASize + singleCoreBSize;
}

void AdaptiveSlidingWindowCubeTiling::AdjustStepK(
    uint64_t leftL1Size, uint64_t& tempStepKa, uint64_t& tempStepKb, bool isStepKa) const
{
    uint64_t oneBaseADataSize =
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * basicTiling_.baseK, inputParams_.aDtype) *
        DB_SIZE;
    uint64_t oneBaseBDataSize =
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN) * basicTiling_.baseK, inputParams_.bDtype) *
        DB_SIZE;
    if (isStepKa) {
        uint64_t singleCoreBSize = tempStepKb * oneBaseBDataSize;
        if (isBFullLoad_) {
            singleCoreBSize = singleCoreBSizeWithFullLoad_;
        }
        if (leftL1Size < singleCoreBSize + oneBaseADataSize) {
            return;
        }
        tempStepKa = (leftL1Size - singleCoreBSize) / oneBaseADataSize;
    } else {
        uint64_t singleCoreASize = tempStepKa * oneBaseADataSize;
        if (isAFullLoad_) {
            singleCoreASize = singleCoreASizeWithFullLoad_;
        }
        if (leftL1Size < singleCoreASize + oneBaseBDataSize) {
            return;
        }
        tempStepKb = (leftL1Size - singleCoreASize) / oneBaseBDataSize;
    }
}

void AdaptiveSlidingWindowCubeTiling::CarryDataSizePass(uint64_t leftL1Size, uint64_t maxStepK)
{
    uint64_t tempStepKa = static_cast<uint64_t>(basicTiling_.stepKa);
    uint64_t tempStepKb = static_cast<uint64_t>(basicTiling_.stepKb);
    if (!isAFullLoad_) {
        tempStepKa = ops::CeilDiv(
            MIN_CARRY_DATA_SIZE_32K,
            GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * basicTiling_.baseK, inputParams_.aDtype));
        tempStepKa = std::min(tempStepKa, maxStepK);
        if (!CheckL1Size(leftL1Size, tempStepKa, tempStepKb)) {
            AdjustStepK(leftL1Size, tempStepKa, tempStepKb, true);
        }
    }
    if (!isBFullLoad_) {
        tempStepKb = ops::CeilDiv(
            MIN_CARRY_DATA_SIZE_32K,
            GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN) * basicTiling_.baseK, inputParams_.bDtype));
        tempStepKb = std::min(tempStepKb, maxStepK);
        if (!CheckL1Size(leftL1Size, tempStepKa, tempStepKb)) {
            AdjustStepK(leftL1Size, tempStepKa, tempStepKb, false);
        }
    }

    if (tempStepKa < static_cast<uint64_t>(basicTiling_.stepKa) ||
        tempStepKb < static_cast<uint64_t>(basicTiling_.stepKb)) {
        return;
    }
    basicTiling_.stepKa = static_cast<uint32_t>(tempStepKa);
    basicTiling_.stepKb = static_cast<uint32_t>(tempStepKb);
    OP_LOGD(inputParams_.opName, "CarryDataSizePass: stepKa stepKb %u %u", basicTiling_.stepKa, basicTiling_.stepKb);
}

void AdaptiveSlidingWindowCubeTiling::BalanceStepKPass(uint64_t leftL1Size)
{
    if (isAFullLoad_ || isBFullLoad_) {
        return;
    }
    if (basicTiling_.stepKa == basicTiling_.stepKb) {
        return;
    }
    uint64_t biggerStepK = static_cast<uint64_t>(std::max(basicTiling_.stepKa, basicTiling_.stepKb));
    if (CheckL1Size(leftL1Size, biggerStepK, biggerStepK)) {
        basicTiling_.stepKa = biggerStepK;
        basicTiling_.stepKb = biggerStepK;
        return;
    }

    uint64_t tempStepKa = static_cast<uint64_t>(basicTiling_.stepKa);
    uint64_t tempStepKb = static_cast<uint64_t>(basicTiling_.stepKb);
    if (tempStepKa > tempStepKb && tempStepKa % tempStepKb == 0UL) {
        uint64_t bestStepKb = tempStepKa;
        for (; bestStepKb >= tempStepKb; --bestStepKb) {
            if (tempStepKa % bestStepKb == 0UL && CheckL1Size(leftL1Size, tempStepKa, bestStepKb)) {
                break;
            }
        }
        tempStepKb = bestStepKb;
    } else if (tempStepKb > tempStepKa && tempStepKb % tempStepKa == 0UL) {
        uint64_t bestStepKa = tempStepKb;
        for (; bestStepKa >= tempStepKa; --bestStepKa) {
            if (tempStepKb % bestStepKa == 0UL && CheckL1Size(leftL1Size, bestStepKa, tempStepKb)) {
                break;
            }
        }
        tempStepKa = bestStepKa;
    } else {
        return;
    }
    basicTiling_.stepKa = static_cast<uint32_t>(tempStepKa);
    basicTiling_.stepKb = static_cast<uint32_t>(tempStepKb);
    OP_LOGD(inputParams_.opName, "BalanceStepKPass: stepKa stepKb %u %u", basicTiling_.stepKa, basicTiling_.stepKb);
}

void AdaptiveSlidingWindowCubeTiling::L1FullLoadCacheLinePass(
    uint64_t& tempStepKa, uint64_t& tempStepKb, uint64_t aCacheLine, uint64_t bCacheLine)
{
    uint32_t maxStepKWithSmallCase = 4U * DB_SIZE;
    if (ops::CeilDiv(basicTiling_.singleCoreK, basicTiling_.baseK) < maxStepKWithSmallCase) {
        return;
    }
    bool isEnableA = CACHE_LINE_512B % aCacheLine == 0;
    bool isEnableB = CACHE_LINE_512B % bCacheLine == 0;
    if (isAFullLoad_) {
        if (inputParams_.transB && isEnableB && (basicTiling_.baseN * bCacheLine <= FULL_LOAD_DATA_SIZE_64K)) {
            tempStepKb *= (CACHE_LINE_512B / bCacheLine);
        }
    } else {
        if (ops::CeilDiv(basicTiling_.singleCoreK, basicTiling_.baseK) < MAX_STEPK_With_BL1_FULL) {
            return;
        }
        if (!inputParams_.transA && isEnableA && (basicTiling_.baseM * aCacheLine <= FULL_LOAD_DATA_SIZE_64K)) {
            tempStepKa *= (CACHE_LINE_512B / aCacheLine);
        }
    }
}

void AdaptiveSlidingWindowCubeTiling::NONL1FullLoadCacheLinePass(
    uint64_t& tempStepKa, uint64_t& tempStepKb, uint64_t aCacheLine, uint64_t bCacheLine)
{
    bool isEnableA = CACHE_LINE_512B % aCacheLine == 0;
    bool isEnableB = CACHE_LINE_512B % bCacheLine == 0;
    uint64_t aDataSize =
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * basicTiling_.baseK, inputParams_.aDtype) *
        tempStepKa;
    uint64_t bDataSize =
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN) * basicTiling_.baseK, inputParams_.bDtype) *
        tempStepKb;
    uint64_t factor = 1UL;
    if (inputParams_.transA && inputParams_.transB) {
        factor = isEnableB ? CACHE_LINE_512B / bCacheLine : 1UL;
    } else if (!inputParams_.transA && !inputParams_.transB) {
        factor = isEnableA ? CACHE_LINE_512B / aCacheLine : 1UL;
    } else {
        if (aDataSize > bDataSize && aCacheLine > bCacheLine && isEnableA) {
            factor = CACHE_LINE_512B / aCacheLine;
        } else if (aDataSize < bDataSize && aCacheLine < bCacheLine && isEnableB) {
            factor = CACHE_LINE_512B / bCacheLine;
        }
    }
    tempStepKa *= factor;
    tempStepKb *= factor;
}

void AdaptiveSlidingWindowCubeTiling::PostCacheLinePass(uint64_t leftL1Size, uint64_t maxStepK)
{
    if (inputParams_.transA && !inputParams_.transB) {
        return;
    }
    uint64_t tempStepKa = static_cast<uint64_t>(basicTiling_.stepKa);
    uint64_t tempStepKb = static_cast<uint64_t>(basicTiling_.stepKb);
    uint64_t aCacheLine =
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseK), inputParams_.aDtype) * tempStepKa;
    uint64_t bCacheLine =
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseK), inputParams_.bDtype) * tempStepKb;

    if (isAFullLoad_ || isBFullLoad_) {
        L1FullLoadCacheLinePass(tempStepKa, tempStepKb, aCacheLine, bCacheLine);
    } else {
        NONL1FullLoadCacheLinePass(tempStepKa, tempStepKb, aCacheLine, bCacheLine);
    }

    if (!CheckL1Size(leftL1Size, tempStepKa, tempStepKb) || tempStepKa > maxStepK || tempStepKb > maxStepK) {
        return;
    }
    basicTiling_.stepKa = static_cast<uint32_t>(tempStepKa);
    basicTiling_.stepKb = static_cast<uint32_t>(tempStepKb);
    OP_LOGD(inputParams_.opName, "PostCacheLinePass: stepKa stepKb %u %u", basicTiling_.stepKa, basicTiling_.stepKb);
}

void AdaptiveSlidingWindowCubeTiling::CalL1TilingDepth4MmadS8S4(uint64_t leftL1Size)
{
    // 当compileInfo_.supportMmadS8S4为true时，使用负载均衡策略
    const char* enableQbmmv3BalanceStepKStr = std::getenv("ENABLE_QBMMV3_BALANCE_STEPK");
    bool enableQbmmv3BalanceStepK = compileInfo_.supportMmadS8S4 && enableQbmmv3BalanceStepKStr != nullptr &&
                               strcmp(enableQbmmv3BalanceStepKStr, "True") == 0;

    // 负载均衡 计算baseM baseN baseK useTailWinLogic默认开启
    if (enableQbmmv3BalanceStepK && !isABFullLoad_ && !isAFullLoad_ && !isBFullLoad_) {
        GetRebalanceStep(leftL1Size);
        return;
    }

    basicTiling_.stepKa = 1U;
    basicTiling_.stepKb = 1U;
    basicTiling_.depthA1 = 1U;
    basicTiling_.depthB1 = 1U;
    if (isABFullLoad_) {
        return;
    }

    uint64_t maxStepK = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    CarryDataSizePass(leftL1Size, maxStepK);
    BalanceStepKPass(leftL1Size);
    PostCacheLinePass(leftL1Size, maxStepK);

    basicTiling_.stepKa = isAFullLoad_ ? 1U : basicTiling_.stepKa;
    basicTiling_.depthA1 = isAFullLoad_ ? basicTiling_.stepKa : basicTiling_.stepKa * DB_SIZE;
    basicTiling_.stepKb = isBFullLoad_ ? 1U : basicTiling_.stepKb;
    basicTiling_.depthB1 = isBFullLoad_ ? basicTiling_.stepKb : basicTiling_.stepKb * DB_SIZE;
}

// ============== 负载均衡方法实现（迁移自BatchMatMulV3）==============

double AdaptiveSlidingWindowCubeTiling::GetHbmBW() const
{
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return 0.0;
    }
    std::string coreCntStr = "8";
    std::string ddrRateStr = "31";
    platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    return GetCoreFreq() * std::atoi(coreCntStr.c_str()) * std::atoi(ddrRateStr.c_str()) / static_cast<double>(KB_SIZE);
}

double AdaptiveSlidingWindowCubeTiling::GetL2BW() const
{
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return 0.0;
    }
    std::string coreCntStr = "8";
    std::string l2RateStr = "100";
    platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    return GetCoreFreq() * std::atoi(coreCntStr.c_str()) * std::atoi(l2RateStr.c_str()) / static_cast<double>(KB_SIZE);
}

double AdaptiveSlidingWindowCubeTiling::GetCoreFreq() const
{
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return 1.4; // 默认频率 1650MHz
    }
    std::string freqStr = "1400";
    platformInfo->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);
    return std::atoi(freqStr.c_str()) / static_cast<double>(THOUSAND_NUM_BALANCE);
}

uint64_t AdaptiveSlidingWindowCubeTiling::GetMaxBaseWithLimit(
    uint64_t baseMNBufferLimit, uint64_t baseAlignUnit, bool isRightMatrix, bool isMemoryBound) const
{
    uint64_t shapeValue = isRightMatrix ? inputParams_.nSize : inputParams_.mSize;
    uint64_t dtypeSize = isRightMatrix ? static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.bDtype)) :
                                         static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype));

    // baseK限制，cube bound场景需要掩盖fixp，约束baseK至少128B，其他场景不做约束
    uint64_t kAlignValue = ops::CeilAlign(inputParams_.kSize, TMP_32); // 这里TMP_32表示最小baseK对齐个数
    uint64_t kLimitValue = isMemoryBound ? TMP_32 : BASIC_BLOCK_K_128_BYTE / dtypeSize;
    uint64_t minKL0 = std::min(kLimitValue, kAlignValue) * dtypeSize;

    // L0 buffer限制
    uint64_t maxBaseMNWithBuffer = baseMNBufferLimit / DATA_SIZE_FP32_OR_INT32 / TMP_32;
    uint64_t maxBaseBlock = std::min(aicoreParams_.l0aSize / DB_SIZE / minKL0, maxBaseMNWithBuffer);

    // bias table约束, 待检查是否要加上
    // if (isRightMatrix && inputParams_.hasBias) {
    //     maxBaseBlock = std::min(maxBaseBlock, compileInfo_.btSize / DB_SIZE / DATA_SIZE_FP32_OR_INT32);
    // }

    // K内轴时，要求kL1至少256B对齐
    bool isKInner = !inputParams_.transA || inputParams_.transB;
    uint64_t kAlignUnit =
        isKInner ? (isMemoryBound ? BASIC_BLOCK_K_256_BYTE : BASIC_BLOCK_K_512_BYTE) / dtypeSize : TMP_32;
    uint64_t maxBaseMNWithKInner = aicoreParams_.l1Size / (2 * DB_SIZE * dtypeSize * std::min(kAlignUnit, kAlignValue));
    maxBaseBlock = std::min(maxBaseBlock, maxBaseMNWithKInner);

    // 输入shape约束
    maxBaseBlock = std::min(ops::CeilAlign(shapeValue, baseAlignUnit), ops::FloorAlign(maxBaseBlock, baseAlignUnit));
    return maxBaseBlock;
}

double AdaptiveSlidingWindowCubeTiling::GetBalanceRateWithTail(
    uint64_t usedCoreNum, uint64_t baseM, uint64_t baseN) const
{
    // 考虑尾轮优化负载均衡率，仅针对cubebound场景生效
    uint64_t batch = inputParams_.batchA;
    uint64_t totalRound = batch * ops::CeilDiv(inputParams_.mSize, baseM) * ops::CeilDiv(inputParams_.nSize, baseN);
    uint64_t mainRound = ops::CeilDiv(totalRound, usedCoreNum) - 1;
    if (mainRound == 0) {
        return (static_cast<double>(batch) * inputParams_.mSize * inputParams_.nSize / usedCoreNum) /
               ((mainRound + 1) * baseM * baseN);
    }
    uint64_t totalTailSplit = ops::FloorDiv(usedCoreNum, (totalRound - usedCoreNum * mainRound));
    if (ops::FloorDiv(baseM * baseN, totalTailSplit) < MIN_TAIL_BLOCK_SIZE) {
        return (static_cast<double>(batch) * inputParams_.mSize * inputParams_.nSize / usedCoreNum) /
               ((mainRound + 1) * baseM * baseN);
    }
    uint64_t tailSplitSqrt = static_cast<uint64_t>(std::sqrt(totalTailSplit));
    uint64_t offset = ops::FloorDiv(totalTailSplit - tailSplitSqrt * tailSplitSqrt, tailSplitSqrt) + 1;
    double tailRound = 1.0 / (tailSplitSqrt * (tailSplitSqrt + offset - 1));
    return (static_cast<double>(inputParams_.mSize) * inputParams_.nSize / usedCoreNum) /
           ((mainRound + tailRound) * baseM * baseN);
}

void AdaptiveSlidingWindowCubeTiling::GetBaseKRebalance()
{
    uint64_t dtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype));
    uint64_t kValueAlign = ops::CeilAlign(inputParams_.kSize, TMP_32);
    uint64_t maxBaseK = aicoreParams_.l0aSize / DB_SIZE / dtypeSize / std::max(adaptiveWin_.baseM, adaptiveWin_.baseN);

    if (kValueAlign <= maxBaseK) {
        adaptiveWin_.baseK = kValueAlign;
        return;
    }

    // K外轴场景
    if (inputParams_.transA && !inputParams_.transB) {
        adaptiveWin_.baseK = ops::FloorAlign(maxBaseK, TMP_32);
        return;
    }

    // K内轴场景：优先256B对齐
    if (maxBaseK * dtypeSize >= BASIC_BLOCK_K_256_BYTE) {
        adaptiveWin_.baseK = ops::FloorAlign(maxBaseK, BASIC_BLOCK_K_256_BYTE / dtypeSize);
        return;
    }

    // 小K场景：从候选集中选择
    std::vector<uint64_t> baseKCandidate = {128, 64, 32, 16};
    for (uint64_t baseK : baseKCandidate) {
        if (maxBaseK >= baseK) {
            adaptiveWin_.baseK = baseK;
            return;
        }
    }
}

void AdaptiveSlidingWindowCubeTiling::GetRebalanceBlock()
{
    // 获取规格，计算相关性能指标
    double hbmBW = GetHbmBW();
    double l2BW = GetL2BW();
    double singleCoreComputePower = GetCoreFreq() * NUM_EIGHT;
    double balanceRateEdge = 0.9;
    double cmr = (static_cast<double>(inputParams_.mSize) + inputParams_.nSize) /
                 (static_cast<double>(inputParams_.mSize) * inputParams_.nSize);
    double computePower = singleCoreComputePower * compileInfo_.aicNum;

    // 初始化usedCoreNum
    basicTiling_.usedCoreNum = compileInfo_.aicNum;
    uint64_t usedCoreNum = basicTiling_.usedCoreNum;

    // 切K场景，要求输出size小于L0C
    uint64_t baseMNBufferLimit = aicoreParams_.l0cSize;

    uint64_t batchNum = inputParams_.batchA;
    double l2CacheUsage = std::max(
        static_cast<double>(
            batchNum * (inputParams_.mSize + inputParams_.nSize) * inputParams_.kSize *
            static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype))) /
            static_cast<double>(compileInfo_.l2Size),
        1.0);

    double cubeBoundEdge =
        (l2BW / computePower) + l2CacheUsage * (1 - l2BW / hbmBW) * cmr - (1 + l2BW / hbmBW) / inputParams_.kSize;

    uint64_t baseMBest =
        std::min(ops::CeilAlign(inputParams_.mSize, TMP_32), static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    uint64_t baseNBest = std::max(
        static_cast<uint64_t>(TMP_32),
        std::min(
            ops::CeilAlign(inputParams_.nSize, TMP_32),
            ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32_OR_INT32 / baseMBest, static_cast<uint64_t>(TMP_32))));
    double cubeBoundParamBest = (1.0 / baseMBest) + (1.0 / baseNBest);
    bool isMemoryBound = cubeBoundParamBest > cubeBoundEdge;
    uint64_t innerAlignUnit = isMemoryBound ? BASIC_BLOCK_SIZE_128 : BASIC_BLOCK_SIZE_64;

    // fixpipe bound场景下，要求baseN是256B对齐，发挥搬出带宽
    double fixpBoundEdge =
        (inputParams_.mSize * inputParams_.nSize * hbmBW) / ((inputParams_.mSize + inputParams_.nSize) * l2BW);
    uint64_t dtypeSizeA = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype));
    uint64_t dtypeSizeB = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.bDtype));
    uint64_t baseMAlignUnit = inputParams_.transA ? innerAlignUnit / dtypeSizeA : static_cast<uint64_t>(TMP_32);
    uint64_t baseNAlignUnit = (static_cast<double>(inputParams_.kSize) < fixpBoundEdge) ?
                                  (BASIC_BLOCK_K_256_BYTE / dtypeSizeB) :
                                  (inputParams_.transB ? static_cast<uint64_t>(TMP_32) : innerAlignUnit / dtypeSizeB);

    // 计算候选解集的上界
    uint64_t maxBaseM = GetMaxBaseWithLimit(baseMNBufferLimit, baseMAlignUnit, false, isMemoryBound);
    uint64_t maxBaseN = GetMaxBaseWithLimit(baseMNBufferLimit, baseNAlignUnit, true, isMemoryBound);

    // 当compileInfo_.supportMmadS8S4为true时，使用负载均衡策略
    const char* enableQbmmv3BalanceMaxBaseMNStr = std::getenv("ENABLE_QBMMV3_BALANCE_MAX_BASEMN");
    bool enableQbmmv3BalanceMaxBaseMN = compileInfo_.supportMmadS8S4 && enableQbmmv3BalanceMaxBaseMNStr != nullptr &&
                               strcmp(enableQbmmv3BalanceMaxBaseMNStr, "True") == 0;
    if (enableQbmmv3BalanceMaxBaseMN) {
        maxBaseM = 256;
        maxBaseN = 256;
    }

    adaptiveWin_.baseM =
        std::max(static_cast<uint64_t>(TMP_32), std::min(maxBaseM, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)));
    adaptiveWin_.baseN = std::max(
        static_cast<uint64_t>(TMP_32),
        std::min(
            maxBaseN,
            ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32_OR_INT32 / adaptiveWin_.baseM, baseNAlignUnit)));

    double cubeBoundParam = (1.0 / adaptiveWin_.baseM) + (1.0 / adaptiveWin_.baseN);
    cubeBoundEdge = cubeBoundEdge * CUBE_BOUND_RATIO;
    double balanceRate = GetBalanceRateWithTail(usedCoreNum, adaptiveWin_.baseM, adaptiveWin_.baseN);

    // 搜索最优解
    for (uint64_t curBaseM = maxBaseM; curBaseM >= 1 && curBaseM <= maxBaseM; curBaseM -= baseMAlignUnit) {
        uint64_t curMaxBaseN =
            std::min(maxBaseN, ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32_OR_INT32 / curBaseM, baseNAlignUnit));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN >= 1 && curBaseN <= curMaxBaseN; curBaseN -= baseNAlignUnit) {
            double curCubeBoundParam = (1.0 / curBaseM) + (1.0 / curBaseN);
            double curBalanceRate = GetBalanceRateWithTail(usedCoreNum, curBaseM, curBaseN);

            // 当前最优解满足负载均衡阈值时，本轮解集无法在计算访存拿到收益时过滤本轮解集
            if (balanceRate >= balanceRateEdge && curCubeBoundParam > cubeBoundParam &&
                curCubeBoundParam > cubeBoundEdge) {
                continue;
            }

            // 当前解满足cubebound并且负载均衡率更高
            bool cubeBoundCond = curCubeBoundParam <= cubeBoundEdge && curBalanceRate > balanceRate;
            // 综合评选负载均衡和计算访存能力
            bool balanceCond =
                ((curCubeBoundParam / curBalanceRate) < (cubeBoundParam / balanceRate)) ||
                ((std::abs(curCubeBoundParam / curBalanceRate - cubeBoundParam / balanceRate) < EPSILON) &&
                 curBalanceRate > balanceRate);

            if (cubeBoundCond || balanceCond) {
                adaptiveWin_.baseM = curBaseM;
                adaptiveWin_.baseN = curBaseN;
                cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
            }
        }
    }

    // 最终约束
    adaptiveWin_.baseM = std::min(ops::CeilAlign(inputParams_.mSize, TMP_32), adaptiveWin_.baseM);
    adaptiveWin_.baseN = std::min(ops::CeilAlign(inputParams_.nSize, TMP_32), adaptiveWin_.baseN);
    GetBaseKRebalance();
}

void AdaptiveSlidingWindowCubeTiling::GetRebalanceStep(uint64_t leftL1Size)
{
    const char* setQbmmv3BalanceMovRatioStr = std::getenv("SET_QBMMV3_BALANCE_MOV_RATIO");
    float headMovRatioThr = 0.25;
    if (setQbmmv3BalanceMovRatioStr != nullptr){
        headMovRatioThr = std::stof(setQbmmv3BalanceMovRatioStr);
    }
    bool isKInner = !inputParams_.transA || inputParams_.transB;
    // Shape约束 && issue queue约束
    uint64_t maxStepK =
        std::min(ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK)), NUM_EIGHT);
    uint64_t kAlignUnit = isKInner ? BASIC_BLOCK_K_512_BYTE / ge::GetSizeByDataType(inputParams_.aDtype) : TMP_32;
    uint64_t resKL1 = 0;
    uint64_t singleMovSize = 0;
    float headMovRatio = 0.f;
    for (uint64_t stepK = 1; stepK <= maxStepK; stepK++) {
        uint64_t curKL1 = basicTiling_.baseK * stepK;
        uint64_t aL1Size = basicTiling_.baseM * curKL1 * ge::GetSizeByDataType(inputParams_.aDtype);
        uint64_t bL1Size = basicTiling_.baseN * curKL1 * ge::GetSizeByDataType(inputParams_.bDtype);

        headMovRatio =
            ((float)stepK / ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK))) /
            ops::CeilDiv(
                ops::CeilDiv(inputParams_.mSize, static_cast<uint64_t>(basicTiling_.baseM)) *
                    ops::CeilDiv(inputParams_.nSize, static_cast<uint64_t>(basicTiling_.baseN)) * inputParams_.batchC,
                static_cast<uint64_t>(basicTiling_.usedCoreNum));

        // 表达式中的2代表让aL1/bL1仅使用一半的L1 Size，避免bank冲突
        if ((aL1Size + bL1Size) * DB_SIZE > leftL1Size ||
            std::max(aL1Size, bL1Size) * DB_SIZE * 2 > aicoreParams_.l1Size) {
            break;
        }
        bool condNoRes = resKL1 == 0;
        bool condKAlign256B = curKL1 % (BASIC_BLOCK_K_256_BYTE / ge::GetSizeByDataType(inputParams_.aDtype)) == 0;
        bool condKAlign =
            resKL1 % kAlignUnit != 0 && (condKAlign256B || (!condKAlign256B && singleMovSize < L1_SINGLE_SIZE_LIMIT));
        bool condMovSize = resKL1 % kAlignUnit == 0 && curKL1 % kAlignUnit == 0 && singleMovSize < L1_SINGLE_SIZE_LIMIT;
        if (condNoRes || ((condKAlign || condMovSize) && headMovRatio <= headMovRatioThr)) {
            resKL1 = curKL1;
            singleMovSize = std::max(aL1Size, bL1Size);
        }
        OP_LOGD(
            inputParams_.opName, "GetRebalanceStep: stepK=%lu, curKL1=%lu, resKL1=%lu, headMovRatio=%f", stepK, curKL1,
            resKL1, headMovRatio);
        OP_LOGD(
            inputParams_.opName, "GetRebalanceStep: condKAlign=%d, condMovSize=%d", static_cast<int>(condKAlign),
            static_cast<int>(condMovSize));
        OP_LOGD(
            inputParams_.opName, "GetRebalanceStep: condKAlign256B=%d, resKL1=%lu, kAlignUnit=%lu, singleMovSize=%lu", static_cast<int>(condKAlign256B),
            resKL1, kAlignUnit, singleMovSize);
    }
    basicTiling_.stepKa = resKL1 / basicTiling_.baseK;
    basicTiling_.stepKb = resKL1 / basicTiling_.baseK;
    basicTiling_.depthA1 = basicTiling_.stepKa * DB_SIZE;
    basicTiling_.depthB1 = basicTiling_.stepKb * DB_SIZE;
    return;
}

bool AdaptiveSlidingWindowCubeTiling::AnalyseSlidingWinInfo()
{
    if (!CalcBasicBlock()) {
        OP_LOGE(inputParams_.opName, "Invalid basic block.");
        return false;
    }
    CalcBlockWindowInfo();

    LoadBalanceDataReset();
    if (!OptimizeEdgeBasicBlock()) {
        OP_LOGE(inputParams_.opName, "OptimizeEdgeBasicBlock failed.");
        return false;
    }
    AnalyseFullLoadInfo();
    // 当compileInfo_.supportMmadS8S4为true时，使用负载均衡策略
    const char* enableQbmmv3BalanceBaseStr = std::getenv("ENABLE_QBMMV3_BALANCE_BASE");
    bool enableQbmmv3BalanceBase = compileInfo_.supportMmadS8S4 && enableQbmmv3BalanceBaseStr != nullptr &&
                               strcmp(enableQbmmv3BalanceBaseStr, "True") == 0;

    // 负载均衡 计算baseM baseN baseK useTailWinLogic默认开启
    if (enableQbmmv3BalanceBase && !isABFullLoad_ && !isAFullLoad_ && !isBFullLoad_) {
        GetRebalanceBlock();
        CalcBlockWindowInfo();
        adaptiveWin_.useTailWinLogic = true;
    }

    CalcTailRoundBasicBlockSplit();
    return true;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantBatchMatmulV3, AdaptiveSlidingWindowCubeTiling, supportedNpuArch, TILING_PRIORITY);
} // namespace optiling

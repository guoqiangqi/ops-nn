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
 * \file adaptive_sliding_window_mix_tiling.cpp
 * \brief
 */
#include <vector>

#include "common/op_host/op_tiling/tiling_type.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_sliding_window_mix_tiling.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

namespace {
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t L1_ALIGN_SIZE = 32;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32;
constexpr uint64_t MX_GROUP_SIZE = 32;
constexpr uint64_t MXFP_DIVISOR_SIZE = 64;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2;
constexpr uint64_t PER_BLOCK_SIZE = 128;
constexpr uint64_t PER_BLOCK_BASE_SIZE_256 = 256;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint64_t BASIC_BLOCK_SIZE_32 = 32;
constexpr uint32_t DB_SIZE = 2;
constexpr uint64_t L2_ALIGN_SIZE = 128;
constexpr uint32_t NUM_HALF = 2;
constexpr uint32_t DATA_SIZE_L0C = 4;
constexpr uint64_t BASEK_LIMIT = 4095;
constexpr uint32_t CORE_RATIO = 2U;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};
}

namespace optiling {

AdaptiveSlidingWindowMixTiling::AdaptiveSlidingWindowMixTiling(gert::TilingContext *context)
    : AdaptiveSlidingWindowTiling(context)
{
}

AdaptiveSlidingWindowMixTiling::AdaptiveSlidingWindowMixTiling(
    gert::TilingContext *context, DequantBmm::QuantBatchMatmulV3TilingDataParams *out)
    : AdaptiveSlidingWindowTiling(context, out)
{
}

bool AdaptiveSlidingWindowMixTiling::CheckCoreNum() const
{
    auto aicNum = compileInfo_.aicNum;
    auto aivNum = compileInfo_.aivNum;
    bool isScaleVecPostProcess =
        inputParams_.isPerChannel && !(inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64);
    bool isMixScene =
        isScaleVecPostProcess || inputParams_.isPertoken || isBf16Mix_ || inputParams_.isPerBlock || isSupportS4S4_;
    if (isMixScene && aivNum != CORE_RATIO * aicNum) {
        OP_LOGE(inputParams_.opName,
                "For mix template, aicNum:aivNum should be 1:2, actual aicNum: %u, aivNum: %u.",
                aicNum, aivNum);
        return false;
    }
    return true;
}

bool AdaptiveSlidingWindowMixTiling::CalcBasicBlock()
{
    if (inputParams_.isPerBlock) {
        if (inputParams_.mSize <= PER_BLOCK_SIZE || inputParams_.mSize % PER_BLOCK_SIZE != 0UL) {
            adaptiveWin_.baseM =
                inputParams_.groupSizeM == 1UL && inputParams_.mSize < PER_BLOCK_SIZE ?
                    (!inputParams_.transA ? ops::CeilAlign(inputParams_.mSize, CUBE_BLOCK) :
                                            ops::CeilAlign(inputParams_.mSize,
                                                           GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype))) :
                    PER_BLOCK_SIZE;
            adaptiveWin_.baseN = inputParams_.nSize % PER_BLOCK_SIZE == 0UL ? PER_BLOCK_BASE_SIZE_256 : PER_BLOCK_SIZE;
        } else {
            adaptiveWin_.baseM = PER_BLOCK_BASE_SIZE_256;
            adaptiveWin_.baseN = PER_BLOCK_SIZE;
        }
        adaptiveWin_.baseK = PER_BLOCK_SIZE;
    } else {
        adaptiveWin_.baseM = std::min(inputParams_.mSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
        adaptiveWin_.baseM = !inputParams_.transA ?
                                 ops::CeilAlign(adaptiveWin_.baseM, CUBE_BLOCK) :
                                 ops::CeilAlign(adaptiveWin_.baseM, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype));
        adaptiveWin_.baseN = std::min(inputParams_.nSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
        adaptiveWin_.baseN = inputParams_.transB ?
                                 ops::CeilAlign(adaptiveWin_.baseN, CUBE_BLOCK) :
                                 ops::CeilAlign(adaptiveWin_.baseN, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.bDtype));
        uint64_t baseKDefaultSize =
            static_cast<uint64_t>(GetShapeWithDataType(BASIC_BLOCK_SIZE_128, inputParams_.aDtype));
        adaptiveWin_.baseK =
            ops::CeilAlign(std::min(baseKDefaultSize, inputParams_.kSize),
                           inputParams_.isMxPerGroup ? MXFP_DIVISOR_SIZE :
                                                      GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype));

        if (compileInfo_.supportMmadS8S4) {
            uint64_t basicBlockSizeA = static_cast<uint64_t>(BASIC_BLOCK_SIZE_128);
            uint64_t basicBlockSizeB = static_cast<uint64_t>(BASIC_BLOCK_SIZE_128);
            if (aicoreParams_.l0aSize / DB_SIZE / adaptiveWin_.baseM >= static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) {
                basicBlockSizeA = static_cast<uint64_t>(BASIC_BLOCK_SIZE_256);
            }
            if (aicoreParams_.l0bSize / DB_SIZE / adaptiveWin_.baseN >= static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) {
                basicBlockSizeB = static_cast<uint64_t>(BASIC_BLOCK_SIZE_256);
            }
            uint64_t minBaseK = std::min(std::min(GetShapeWithDataType(basicBlockSizeA, inputParams_.aDtype),
                                                  GetShapeWithDataType(basicBlockSizeB, inputParams_.bDtype)),
                                         inputParams_.kSize);
            uint64_t maxAlignSize = std::max(GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype),
                                             GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.bDtype));
            adaptiveWin_.baseK = ops::CeilAlign(minBaseK, maxAlignSize);
        }
    }

    uint64_t oriBlock = GetBatchCoreCnt() * ops::CeilDiv(inputParams_.mSize, adaptiveWin_.baseM) *
                        ops::CeilDiv(inputParams_.nSize, adaptiveWin_.baseN);
    if (oriBlock < aicoreParams_.aicNum) {
        if (compileInfo_.supportMmadS8S4) {
            AdjustBasicBlock4MmadS8S4(oriBlock);
        } else if (inputParams_.isPerBlock) {
            AdjustPerblockBasicBlock();
        } else {
            AdjustBasicBlock();
        }
        OP_TILING_CHECK(
            adaptiveWin_.baseM == 0UL || adaptiveWin_.baseN == 0UL || adaptiveWin_.baseK == 0UL,
            CUBE_INNER_ERR_REPORT(
                inputParams_.opName,
                "BaseM, baseN and baseK should be greater than 0, but baseM: %lu, baseN: %lu, baseK: %lu,",
                adaptiveWin_.baseM, adaptiveWin_.baseN, adaptiveWin_.baseK),
            return false);
    }
    return true;
}

void AdaptiveSlidingWindowMixTiling::CalL1Tiling()
{
    basicTiling_.usedCoreNum = CalUsedCoreNum();
    OP_LOGD(inputParams_.opName, "coreNum: %u", basicTiling_.usedCoreNum);
    basicTiling_.baseM = adaptiveWin_.baseM;
    basicTiling_.baseN = adaptiveWin_.baseN;
    basicTiling_.baseK = adaptiveWin_.baseK;
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;
    basicTiling_.singleCoreM = std::min(inputParams_.mSize, static_cast<uint64_t>(basicTiling_.baseM));
    basicTiling_.singleCoreN = std::min(inputParams_.nSize, static_cast<uint64_t>(basicTiling_.baseN));
    basicTiling_.singleCoreK = inputParams_.kSize;

    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    if (inputParams_.cDtype == ge::DT_INT32) {
        scaleDtypeSize = 0;
    }
    uint64_t totalL1Size = aicoreParams_.l1Size;

    basicTiling_.iterateOrder = 0U;
    basicTiling_.dbL0c =
        ((basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <= aicoreParams_.l0cSize) &&
         CheckBiasAndScale(basicTiling_.baseN, DB_SIZE)) ?
            DB_SIZE :
            1U;
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0UL;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? basicTiling_.baseN * scaleDtypeSize : 0UL;
    uint64_t leftL1Size = totalL1Size - singleCoreBiasSize - singleCoreScaleSize;

    if (IsCalL1TilingDepth4MmadS8S4()) {
        CalL1TilingDepth4MmadS8S4(leftL1Size);
    } else if (isAFullLoad_) {
        CalL1TilingDepthAfullload(leftL1Size);
    } else {
        CalL1TilingDepthNotfullload(leftL1Size);
    }
}

void AdaptiveSlidingWindowMixTiling::CalL1TilingDepthAfullload(uint64_t leftL1Size)
{
    basicTiling_.stepKa = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    basicTiling_.depthA1 = basicTiling_.stepKa;

    uint64_t singleCoreASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.singleCoreK, inputParams_.aDtype);
    uint64_t leftL1SizeAfterFullA = leftL1Size - ops::CeilAlign(singleCoreASize, L1_ALIGN_SIZE);
    uint64_t basebSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);

    if (inputParams_.isMxPerGroup) {
        uint64_t singleCoreScaleASize = GetSizeWithDataType(
            basicTiling_.singleCoreM *
                ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(basicTiling_.singleCoreK), MX_GROUP_SIZE),
                               MXFP_MULTI_BASE_SIZE),
            inputParams_.perTokenScaleDtype);
        basicTiling_.scaleFactorA = 1U;
        leftL1SizeAfterFullA -= ops::CeilAlign(singleCoreScaleASize, L1_ALIGN_SIZE);
        basicTiling_.depthB1 = GetDepthB1AfullLoad(leftL1SizeAfterFullA);
        basicTiling_.stepKb = basicTiling_.depthB1 == 1U ? basicTiling_.depthB1 : basicTiling_.depthB1 / DB_SIZE;
        basicTiling_.scaleFactorB = GetScaleFactorBAfullLoad(
            leftL1SizeAfterFullA - ops::CeilAlign(basicTiling_.depthB1 * basebSize, L1_ALIGN_SIZE));
    } else {
        basicTiling_.depthB1 = GetDepthB1AfullLoad(leftL1SizeAfterFullA);
    }

    basicTiling_.stepKb = basicTiling_.depthB1 == 1U ? basicTiling_.depthB1 : basicTiling_.depthB1 / DB_SIZE;
}

void AdaptiveSlidingWindowMixTiling::CalL1TilingDepthNotfullload(uint64_t leftL1Size)
{
    if (inputParams_.isMxPerGroup || isA8W8GB()) {
        uint64_t baseASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.baseK, inputParams_.aDtype);
        uint64_t baseBSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);
        uint64_t baseScaleASize = GetSizeWithDataType(
            ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(basicTiling_.baseK), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE) *
                basicTiling_.baseM,
            inputParams_.perTokenScaleDtype);
        uint64_t baseScaleBSize = GetSizeWithDataType(
            ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(basicTiling_.baseK), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE) *
                basicTiling_.baseN,
            inputParams_.scaleDtype);
        uint64_t baseL1Size = baseASize + baseBSize + baseScaleASize + baseScaleBSize;
        uint64_t depthInit = GetDepthA1B1(leftL1Size, baseL1Size, 1UL);
        uint64_t leftL1SizeByDepthInit = leftL1Size - depthInit * baseL1Size;
        uint64_t depthASec = GetDepthA1B1(leftL1SizeByDepthInit, (baseASize + baseScaleASize) * depthInit, depthInit);
        uint64_t depthBSec = GetDepthA1B1(leftL1SizeByDepthInit, (baseBSize + baseScaleBSize) * depthInit, depthInit);
        basicTiling_.depthA1 = std::max(depthASec, depthBSec);
        basicTiling_.depthB1 = basicTiling_.depthA1;
        if (basicTiling_.depthA1 * baseL1Size > leftL1Size) {
            basicTiling_.depthA1 = depthASec >= depthBSec ? depthASec : depthInit;
            basicTiling_.depthB1 = depthASec < depthBSec ? depthBSec : depthInit;
        }
        CalStepKs();
        CalScaleFactors(baseASize, baseBSize, baseScaleASize, baseScaleBSize);
    } else {
        basicTiling_.depthA1 =
            leftL1Size / NUM_HALF /
            GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM * basicTiling_.baseK), inputParams_.aDtype);
        basicTiling_.depthB1 =
            leftL1Size / NUM_HALF /
            GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN * basicTiling_.baseK), inputParams_.bDtype);
        CalStepKs();
    }
}

void AdaptiveSlidingWindowMixTiling::CalL1TilingDepth4MmadS8S4(uint64_t leftL1Size)
{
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

REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantBatchMatmulV3, AdaptiveSlidingWindowMixTiling, supportedNpuArch, strategy::MIX_ASW);
} // namespace optiling

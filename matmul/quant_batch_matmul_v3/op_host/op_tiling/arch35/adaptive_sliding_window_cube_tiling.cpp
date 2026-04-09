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
#include "quant_batch_matmul_v3_tiling_strategy.h"

namespace {
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t L1_ALIGN_SIZE = 32;
constexpr uint64_t L2_ALIGN_SIZE = 128UL;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t MTE2_MIN_LOAD_SIZE_ARCH3510 = 32768UL;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t DATA_SIZE_L0C = 4;
constexpr uint32_t NUM_HALF = 2;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510),
                                               static_cast<int32_t>(NpuArch::DAV_RESV)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::CUBE_ASW;
}

namespace optiling {

AdaptiveSlidingWindowCubeTiling::AdaptiveSlidingWindowCubeTiling(gert::TilingContext *context)
    : AdaptiveSlidingWindowTiling(context)
{
}

AdaptiveSlidingWindowCubeTiling::AdaptiveSlidingWindowCubeTiling(
    gert::TilingContext *context, DequantBmm::QuantBatchMatmulV3TilingDataParams *out)
    : AdaptiveSlidingWindowTiling(context, out)
{
}

ge::graphStatus AdaptiveSlidingWindowCubeTiling::DoOpTiling()
{
    SetBf16Compat();
    if (!CheckCoreNum()) {
        OP_LOGE(inputParams_.opName, "CheckCoreNum fail.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(inputParams_.opName, "DoOpTiling of adaptive sliding window cube tiling strategy.");
    if (!AnalyseSlidingWinInfo()) {
        OP_LOGE(inputParams_.opName, "DoOpTiling fail");
        return ge::GRAPH_FAILED;
    }
    CalL1Tiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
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
    return compileInfo_.supportMmadS8S4 ||
           (((inputParams_.isDoubleScale && !inputParams_.isPerChannel) || isCubePerTensor || isCubePerChannel) &&
            inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ);
}

bool AdaptiveSlidingWindowCubeTiling::AnalyseSlidingWinInfo()
{
    if (!CalcBasicBlock()) {
        OP_LOGE(inputParams_.opName, "inappropriate basicBlock");
        return false;
    }
    CalcBlockWindowInfo();

    LoadBalanceDataReset();
    if (!OptimizeEdgeBasicBlock()) {
        OP_LOGE(inputParams_.opName, "OptimizeEdgeBasicBlock fail");
        return false;
    }
    IsABFullLoad();
    if (isABFullLoad_) {
        adaptiveWin_.useTailWinLogic = false;
        return true;
    }
    IsAFullLoad();
    IsBFullLoad();
    if (adaptiveWin_.useTailWinLogic) {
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
    return true;
}

bool AdaptiveSlidingWindowCubeTiling::CalcBasicBlock()
{
    adaptiveWin_.baseM = std::min(inputParams_.mSize, BASIC_BLOCK_SIZE_256);
    adaptiveWin_.baseM =
        !inputParams_.transA ?
            ops::CeilAlign(adaptiveWin_.baseM, CUBE_BLOCK) :
            ops::CeilAlign(adaptiveWin_.baseM, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype));
    adaptiveWin_.baseN = std::min(inputParams_.nSize, BASIC_BLOCK_SIZE_256);
    adaptiveWin_.baseN =
        inputParams_.transB ?
            ops::CeilAlign(adaptiveWin_.baseN, CUBE_BLOCK) :
            ops::CeilAlign(adaptiveWin_.baseN, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.bDtype));

    if (compileInfo_.supportMmadS8S4) {
        uint64_t basicBlockSizeA = BASIC_BLOCK_SIZE_128;
        uint64_t basicBlockSizeB = BASIC_BLOCK_SIZE_128;
        if (aicoreParams_.l0aSize / DB_SIZE / adaptiveWin_.baseM >= BASIC_BLOCK_SIZE_256) {
            basicBlockSizeA = BASIC_BLOCK_SIZE_256;
        }
        if (aicoreParams_.l0bSize / DB_SIZE / adaptiveWin_.baseN >= BASIC_BLOCK_SIZE_256) {
            basicBlockSizeB = BASIC_BLOCK_SIZE_256;
        }
        uint64_t minBaseK = std::min(std::min(GetShapeWithDataType(basicBlockSizeA, inputParams_.aDtype),
                                              GetShapeWithDataType(basicBlockSizeB, inputParams_.bDtype)),
                                     inputParams_.kSize);
        uint64_t maxAlignSize = std::max(GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype),
                                         GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.bDtype));
        adaptiveWin_.baseK = ops::CeilAlign(minBaseK, maxAlignSize);
    } else {
        uint64_t baseKDefaultSize = GetShapeWithDataType(BASIC_BLOCK_SIZE_128, inputParams_.aDtype);
        adaptiveWin_.baseK = ops::CeilAlign(
            std::min(baseKDefaultSize, inputParams_.kSize),
            GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype));
    }

    uint64_t oriBlock = GetBatchCoreCnt() * ops::CeilDiv(inputParams_.mSize, adaptiveWin_.baseM) *
                        ops::CeilDiv(inputParams_.nSize, adaptiveWin_.baseN);
    if (oriBlock < aicoreParams_.aicNum) {
        if (compileInfo_.supportMmadS8S4) {
            AdjustBasicBlock4MmadS8S4(oriBlock);
        } else {
            AdjustBasicBlock();
        }
    }
    OP_TILING_CHECK(
        adaptiveWin_.baseM == 0UL || adaptiveWin_.baseN == 0UL || adaptiveWin_.baseK == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName,
            "BaseM, baseN and baseK should be greater than 0, but baseM: %lu, baseN: %lu, baseK: %lu,",
            adaptiveWin_.baseM, adaptiveWin_.baseN, adaptiveWin_.baseK),
        return false);
    return true;
}

void AdaptiveSlidingWindowCubeTiling::CalL1Tiling()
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

    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    if (inputParams_.cDtype == ge::DT_INT32) {
        scaleDtypeSize = 0;
    }
    uint64_t totalL1Size = aicoreParams_.l1Size;

    basicTiling_.iterateOrder = 0U;
    basicTiling_.dbL0c =
        ((basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <= aicoreParams_.l0cSize) &&
         CheckBiasAndScale(basicTiling_.baseN, DB_SIZE)) ? DB_SIZE : 1U;
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0UL;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? basicTiling_.baseN * scaleDtypeSize : 0UL;
    uint64_t leftL1Size = totalL1Size - singleCoreBiasSize - singleCoreScaleSize;

    if (compileInfo_.supportMmadS8S4) {
        CalL1TilingDepth4MmadS8S4(leftL1Size);
    } else if (isAFullLoad_) {
        CalL1TilingDepthAfullload(leftL1Size);
    } else {
        CalL1TilingDepthNotfullload(leftL1Size);
    }
}

void AdaptiveSlidingWindowCubeTiling::IsAFullLoad()
{
    if (inputParams_.batchA != 1UL || isTilingOut_ || inputParams_.cDtype == ge::DT_INT32) {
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
    bool blockCntCmp = adaptiveWin_.mBlockCnt <= adaptiveWin_.nBlockCnt;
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

void AdaptiveSlidingWindowCubeTiling::IsBFullLoad()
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
        (inputParams_.transB
             ? ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype), CUBE_REDUCE_BLOCK)
             : GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.bDtype));

    isBFullLoad_ =
        singleCoreBSizeWithFullLoad_ <= aicoreParams_.l1Size / NUM_HALF &&
        adaptiveWin_.mBlockCnt > adaptiveWin_.nBlockCnt &&
        (((adaptiveWin_.nBlockCnt == 1UL || adaptiveWin_.nBlockCnt == 2UL || adaptiveWin_.nBlockCnt == 4UL) &&
          aicoreParams_.aicNum >= adaptiveWin_.nBlockCnt && aicoreParams_.aicNum % adaptiveWin_.nBlockCnt == 0) ||
         adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum);
}

void AdaptiveSlidingWindowCubeTiling::IsABFullLoad()
{
    if (inputParams_.batchA != 1 || inputParams_.batchB != 1 || isTilingOut_ ||
        !compileInfo_.supportMmadS8S4 || inputParams_.aDtype != ge::DT_INT8 ||
        !(inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16)) {
        isABFullLoad_ = false;
        return;
    }
    singleCoreASizeWithFullLoad_ =
        adaptiveWin_.baseM *
        (inputParams_.transA
             ? GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.aDtype)
             : ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype), CUBE_REDUCE_BLOCK));
    singleCoreBSizeWithFullLoad_ =
        adaptiveWin_.baseN *
        (inputParams_.transB
             ? ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype), CUBE_REDUCE_BLOCK)
             : GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.bDtype));

    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? basicTiling_.baseN * scaleDtypeSize : 0;
    uint64_t singleCoreABSize = singleCoreASizeWithFullLoad_ + singleCoreBSizeWithFullLoad_;
    constexpr uint64_t AB_L1_SINGLE_LOAD_THRESHOLD = 64 * 1024UL;
    constexpr uint64_t AB_L1_BOTH_LOAD_THRESHOLD = 272 * 1024UL;

    isABFullLoad_ = singleCoreABSize + singleCoreBiasSize + singleCoreScaleSize <= aicoreParams_.l1Size &&
                    adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum &&
                    (singleCoreASizeWithFullLoad_ <= AB_L1_SINGLE_LOAD_THRESHOLD ||
                     singleCoreBSizeWithFullLoad_ <= AB_L1_SINGLE_LOAD_THRESHOLD) &&
                    singleCoreABSize <= AB_L1_BOTH_LOAD_THRESHOLD;
}

void AdaptiveSlidingWindowCubeTiling::CalL1TilingDepthAfullload(uint64_t leftL1Size)
{
    basicTiling_.stepKa = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    basicTiling_.depthA1 = basicTiling_.stepKa;

    uint64_t singleCoreASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.singleCoreK, inputParams_.aDtype);
    uint64_t leftL1SizeAfterFullA = leftL1Size - ops::CeilAlign(singleCoreASize, L1_ALIGN_SIZE);
    basicTiling_.depthB1 = GetDepthB1AfullLoad(leftL1SizeAfterFullA);
    basicTiling_.stepKb = basicTiling_.depthB1 == 1U ? basicTiling_.depthB1 : basicTiling_.depthB1 / DB_SIZE;
}

void AdaptiveSlidingWindowCubeTiling::CalL1TilingDepthNotfullload(uint64_t leftL1Size)
{
    basicTiling_.depthA1 =
        leftL1Size / NUM_HALF /
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM * basicTiling_.baseK), inputParams_.aDtype);
    basicTiling_.depthB1 =
        leftL1Size / NUM_HALF /
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN * basicTiling_.baseK), inputParams_.bDtype);
    CalStepKs();
}

void AdaptiveSlidingWindowCubeTiling::CalL1TilingDepth4MmadS8S4(uint64_t leftL1Size)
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

void AdaptiveSlidingWindowCubeTiling::CalStepKs()
{
    basicTiling_.stepKa = basicTiling_.depthA1 / DB_SIZE;
    basicTiling_.stepKb = basicTiling_.depthB1 / DB_SIZE;

    if (basicTiling_.stepKa * basicTiling_.baseK > inputParams_.kSize) {
        basicTiling_.stepKa = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    }

    if (basicTiling_.stepKb * basicTiling_.baseK > inputParams_.kSize) {
        basicTiling_.stepKb = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    }

    if (basicTiling_.stepKa > basicTiling_.stepKb) {
        basicTiling_.stepKa = basicTiling_.stepKa / basicTiling_.stepKb * basicTiling_.stepKb;
    }
    if (basicTiling_.stepKb > basicTiling_.stepKa) {
        basicTiling_.stepKb = basicTiling_.stepKb / basicTiling_.stepKa * basicTiling_.stepKa;
    }
    basicTiling_.depthA1 = basicTiling_.stepKa * DB_SIZE;
    basicTiling_.depthB1 = basicTiling_.stepKb * DB_SIZE;
}

uint64_t AdaptiveSlidingWindowCubeTiling::GetDepthB1AfullLoad(uint64_t leftSize)
{
    uint64_t stepKbBase = 1UL;
    if (inputParams_.transB) {
        uint64_t singleBaseKSize = GetSizeWithDataType(basicTiling_.baseK, inputParams_.bDtype);
        if (singleBaseKSize < L2_ALIGN_SIZE) {
            stepKbBase = ops::CeilDiv(L2_ALIGN_SIZE, singleBaseKSize);
        }
    }

    uint64_t basebSize =
        GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK * stepKbBase, inputParams_.bDtype);
    uint64_t stepKbBaseScale = 1UL;
    if (leftSize >= MTE2_MIN_LOAD_SIZE_ARCH3510 * DB_SIZE) {
        stepKbBaseScale = ops::CeilDiv(MTE2_MIN_LOAD_SIZE_ARCH3510, basebSize);
    } else {
        stepKbBaseScale = ops::CeilDiv(leftSize / DB_SIZE, basebSize);
    }
    stepKbBase = stepKbBase * stepKbBaseScale;

    uint64_t refinedStepkb = 2UL;
    if (stepKbBase == 1UL && inputParams_.kSize > static_cast<uint64_t>(basicTiling_.baseK) &&
        leftSize > basebSize * refinedStepkb) {
        stepKbBase = refinedStepkb;
    }

    return stepKbBase * DB_SIZE;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantBatchMatmulV3, AdaptiveSlidingWindowCubeTiling, supportedNpuArch, TILING_PRIORITY);
} // namespace optiling

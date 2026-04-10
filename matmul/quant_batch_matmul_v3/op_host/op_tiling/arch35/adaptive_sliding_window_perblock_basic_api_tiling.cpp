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
 * \file adaptive_sliding_window_perblock_basic_api_tiling.cpp
 * \brief
 */

#include "common/op_host/op_tiling/tiling_type.h"
#include "quant_batch_matmul_v3_checker.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_sliding_window_perblock_basic_api_tiling.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

using namespace QuantBatchMatmulV3Arch35TilingKey;
using Ops::NN::MathUtil;

namespace {
constexpr uint64_t CUBE_BLOCK = 16UL;
constexpr uint64_t L1_ALIGN_SIZE = 32UL;
constexpr uint64_t L2_ALIGN_SIZE = 128UL;
constexpr uint64_t BASEM_BASEN_RATIO = 2UL;
constexpr uint64_t PER_BLOCK_SIZE = 128UL;
constexpr uint64_t PER_BLOCK_BASE_SIZE_256 = 256UL;
constexpr uint64_t MX_GROUP_SIZE = 32UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t NUM_HALF = 2;
constexpr uint32_t DATA_SIZE_L0C = 4;

constexpr uint8_t L1_TWO_BUFFER = 2;
constexpr uint8_t L1_FOUR_BUFFER = 4;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::PERBLOCK_BASIC_API_ASW;
}

namespace optiling {

AdaptiveSlidingWindowPerblockBasicAPITiling::AdaptiveSlidingWindowPerblockBasicAPITiling(gert::TilingContext *context)
    : AdaptiveSlidingWindowTiling(context), tilingData_(tilingDataSelf_)
{
    Reset();
}

AdaptiveSlidingWindowPerblockBasicAPITiling::AdaptiveSlidingWindowPerblockBasicAPITiling(
    gert::TilingContext *context, DequantBmm::QuantBatchMatmulV3BasicAPITilingData *out)
    : AdaptiveSlidingWindowTiling(context, nullptr), tilingData_(*out)
{
    Reset();
    InitCompileInfo();
    inputParams_.Reset();
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::Reset()
{
    if (!isTilingOut_) {
        tilingData_ = DequantBmm::QuantBatchMatmulV3BasicAPITilingData();
        OP_TILING_CHECK(memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                                 0, context_->GetRawTilingData()->GetCapacity()) != EOK,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Fail to clear tiling data"), return);
    }
}

ge::graphStatus AdaptiveSlidingWindowPerblockBasicAPITiling::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);
    auto ret = QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
    return ret;
}

bool AdaptiveSlidingWindowPerblockBasicAPITiling::IsCapable()
{
    return inputParams_.isPerBlock && inputParams_.bFormat == ge::FORMAT_ND;
}

uint64_t AdaptiveSlidingWindowPerblockBasicAPITiling::GetBatchCoreCnt() const
{
    return inputParams_.batchC;
}

bool AdaptiveSlidingWindowPerblockBasicAPITiling::CheckDtype() const
{
    auto* qmmV3Checker = new (std::nothrow) QuantBatchMatmulV3Checker(context_, inputParams_);
    OP_TILING_CHECK(
        qmmV3Checker == nullptr, CUBE_INNER_ERR_REPORT(inputParams_.opName, "Failed to instantiate qmmV3Checker"),
        return false);
    bool res = qmmV3Checker->CheckDtype();
    delete qmmV3Checker;
    OP_TILING_CHECK(!res, CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckDtype fail"), return false);
    return true;
}

bool AdaptiveSlidingWindowPerblockBasicAPITiling::CheckShape(
    const std::vector<gert::Shape*>& mandtoryShape, const gert::StorageShape* biasShape,
    const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const
{
    auto* qmmV3Checker = new (std::nothrow) QuantBatchMatmulV3Checker(context_, inputParams_);
    OP_TILING_CHECK(qmmV3Checker == nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Failed to instantiate qmmV3Checker"), return false);
    bool res = qmmV3Checker->CheckShape(mandtoryShape, biasShape, pertokenShape, dimValueOfMKN);
    delete qmmV3Checker;
    OP_TILING_CHECK(!res, CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckShape fail"), return false);
    return true;
}

bool AdaptiveSlidingWindowPerblockBasicAPITiling::CalcBasicBlock()
{
    if (inputParams_.mSize <= PER_BLOCK_SIZE || inputParams_.mSize % PER_BLOCK_SIZE != 0UL) {
        adaptiveWin_.baseM =
            inputParams_.groupSizeM == 1UL && inputParams_.mSize < PER_BLOCK_SIZE ?
                (!inputParams_.transA ?
                     ops::CeilAlign(inputParams_.mSize, CUBE_BLOCK) :
                     ops::CeilAlign(inputParams_.mSize, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype))) :
                PER_BLOCK_SIZE;
        if (inputParams_.nSize % PER_BLOCK_SIZE == 0UL) {
            adaptiveWin_.baseN = PER_BLOCK_BASE_SIZE_256;
        } else {
            adaptiveWin_.baseN = PER_BLOCK_SIZE;
        }
    } else {
        adaptiveWin_.baseM = PER_BLOCK_BASE_SIZE_256;
        adaptiveWin_.baseN = PER_BLOCK_SIZE;
    }
    adaptiveWin_.baseK = PER_BLOCK_SIZE;

    uint64_t oriBlock = GetBatchCoreCnt() * ops::CeilDiv(inputParams_.mSize, adaptiveWin_.baseM) *
                        ops::CeilDiv(inputParams_.nSize, adaptiveWin_.baseN);
    if (oriBlock < aicoreParams_.aicNum) {
        AdjustPerblockBasicBlock();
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

void AdaptiveSlidingWindowPerblockBasicAPITiling::AdjustPertileBasicBlock(uint64_t coreNumMN)
{
    uint64_t baseMAlignNum =
        inputParams_.transA ? GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.aDtype) : CUBE_BLOCK;
    uint64_t baseNAlignNum =
        !inputParams_.transB ? GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.bDtype) : CUBE_BLOCK;
    uint64_t adjustBaseM = adaptiveWin_.baseM;
    uint64_t adjustBaseN = adaptiveWin_.baseN;
    uint64_t adjustMCore = MathUtil::CeilDivision(inputParams_.mSize, adjustBaseM);
    uint64_t adjustNCore = MathUtil::CeilDivision(inputParams_.nSize, adjustBaseN);

    adjustMCore = coreNumMN / adjustNCore;
    adjustBaseM = ops::CeilAlign(MathUtil::CeilDivision(inputParams_.mSize, adjustMCore), baseMAlignNum);
    adjustMCore = MathUtil::CeilDivision(inputParams_.mSize, adjustBaseM);

    while (adjustBaseN / NUM_HALF >= baseNAlignNum &&
           adjustMCore * MathUtil::CeilDivision(inputParams_.nSize, adjustBaseN / NUM_HALF) <= coreNumMN) {
        adjustBaseN = adjustBaseN / NUM_HALF;
        adjustNCore = MathUtil::CeilDivision(inputParams_.nSize, adjustBaseN);
    }

    while (adjustBaseN > adjustBaseM * BASEM_BASEN_RATIO && adjustBaseN / NUM_HALF >= baseNAlignNum) {
        uint64_t tempBaseN = adjustBaseN / NUM_HALF;
        uint64_t tempNCore = MathUtil::CeilDivision(inputParams_.nSize, tempBaseN);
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

    adaptiveWin_.baseM = adjustBaseM;
    adaptiveWin_.baseN = adjustBaseN;
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::AdjustPerblockBasicBlock()
{
    uint64_t coreNumMN = aicoreParams_.aicNum / GetBatchCoreCnt();
    if (inputParams_.groupSizeM == 1UL) {
        AdjustPertileBasicBlock(coreNumMN);
    } else {
        if (adaptiveWin_.baseM == PER_BLOCK_BASE_SIZE_256 &&
            ops::CeilDiv(inputParams_.mSize, PER_BLOCK_SIZE) * ops::CeilDiv(inputParams_.nSize, adaptiveWin_.baseN) <=
                coreNumMN) {
            adaptiveWin_.baseM = PER_BLOCK_SIZE;
        } else if (
            adaptiveWin_.baseN == PER_BLOCK_BASE_SIZE_256 &&
            ops::CeilDiv(inputParams_.mSize, adaptiveWin_.baseM) * ops::CeilDiv(inputParams_.nSize, PER_BLOCK_SIZE) <=
                coreNumMN) {
            adaptiveWin_.baseN = PER_BLOCK_SIZE;
        }
    }
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::CalL1Tiling()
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
         CheckBiasAndScale(basicTiling_.baseN, DB_SIZE)) ?
            DB_SIZE :
            1U;
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0UL;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? basicTiling_.baseN * scaleDtypeSize : 0UL;
    uint64_t leftL1Size = totalL1Size - singleCoreBiasSize - singleCoreScaleSize;
    CalL1TilingDepthNotfullload(leftL1Size);
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::CalL1TilingDepthNotfullload(uint64_t leftL1Size)
{
    if (isA8W8GB()) {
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
        return;
    }

    basicTiling_.depthA1 =
        leftL1Size / NUM_HALF /
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM * basicTiling_.baseK), inputParams_.aDtype);
    basicTiling_.depthB1 =
        leftL1Size / NUM_HALF /
        GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN * basicTiling_.baseK), inputParams_.bDtype);
    CalStepKs();
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::CalStepKs()
{
    basicTiling_.stepKa = basicTiling_.depthA1 / DB_SIZE;
    basicTiling_.stepKb = basicTiling_.depthB1 / DB_SIZE;

    if (static_cast<uint64_t>(basicTiling_.stepKa * basicTiling_.baseK) > inputParams_.kSize) {
        basicTiling_.stepKa = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    }

    if (static_cast<uint64_t>(basicTiling_.stepKb * basicTiling_.baseK) > inputParams_.kSize) {
        basicTiling_.stepKb = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    }

    if (basicTiling_.stepKa > basicTiling_.stepKb) {
        basicTiling_.stepKa = basicTiling_.stepKa / basicTiling_.stepKb * basicTiling_.stepKb;
    }
    if (basicTiling_.stepKb > basicTiling_.stepKa) {
        basicTiling_.stepKb = basicTiling_.stepKb / basicTiling_.stepKa * basicTiling_.stepKa;
    }
    basicTiling_.stepKa = std::min(basicTiling_.stepKa, static_cast<uint32_t>(4));
    basicTiling_.stepKb = std::min(basicTiling_.stepKb, static_cast<uint32_t>(4));
    basicTiling_.depthA1 = basicTiling_.stepKa * DB_SIZE;
    basicTiling_.depthB1 = basicTiling_.stepKb * DB_SIZE;
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::CalcTailBasicBlock()
{
    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    const bool isPreSplitM = adaptiveWin_.mTail >= adaptiveWin_.nTail;
    auto& preSplitValid = isPreSplitM ? mTile : nTile;
    auto& secSplitValid = isPreSplitM ? nTile : mTile;
    uint64_t tileMax = aicoreParams_.aicNum / adaptiveWin_.tailWinBlockCnt;
    uint64_t baseMAlignNum =
        inputParams_.transA ? GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.aDtype) : CUBE_BLOCK;
    uint64_t baseNAlignNum =
        !inputParams_.transB ? GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.bDtype) : CUBE_BLOCK;
    uint64_t mTileMax =
        std::min(tileMax, MathUtil::CeilDivision(std::min(inputParams_.mSize, adaptiveWin_.baseM), baseMAlignNum));
    uint64_t nTileMax =
        std::min(tileMax, MathUtil::CeilDivision(std::min(inputParams_.nSize, adaptiveWin_.baseN), baseNAlignNum));
    uint64_t preSplitMax = isPreSplitM ? mTileMax : nTileMax;
    uint64_t secSplitMax = isPreSplitM ? nTileMax : mTileMax;

    while ((preSplit < preSplitMax && CalUsedCoreNum(preSplit + 1UL, secSplit) <= aicoreParams_.aicNum) ||
           (secSplit < secSplitMax && CalUsedCoreNum(preSplit, secSplit + 1UL) <= aicoreParams_.aicNum)) {
        if (preSplit < preSplitMax && CalUsedCoreNum(preSplit + 1UL, secSplit) <= aicoreParams_.aicNum) {
            ++preSplit;
            preSplitValid = preSplit;
        }
        if (secSplit < secSplitMax && CalUsedCoreNum(preSplit, secSplit + 1UL) <= aicoreParams_.aicNum) {
            ++secSplit;
            secSplitValid = secSplit;
        }
    }
    adaptiveWin_.mTailTile = mTile;
    adaptiveWin_.nTailTile = nTile;
}

ge::graphStatus AdaptiveSlidingWindowPerblockBasicAPITiling::DoOpTiling()
{
    if (!CheckCoreNum()) {
        OP_LOGE(inputParams_.opName, "CheckCoreNum fail.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(inputParams_.opName, "DoOpTiling of adaptive sliding window perblock basic api tiling strategy.");
    if (!AnalyseSlidingWinInfo()) {
        OP_LOGE(inputParams_.opName, "DoOpTiling fail");
        return ge::GRAPH_FAILED;
    }
    CalL1Tiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveSlidingWindowPerblockBasicAPITiling::DoLibApiTiling()
{
    tilingData_.matmulTiling.m = inputParams_.mSize;
    tilingData_.matmulTiling.n = inputParams_.nSize;
    tilingData_.matmulTiling.k = inputParams_.kSize;

    tilingData_.matmulTiling.baseM = basicTiling_.baseM;
    tilingData_.matmulTiling.baseN = basicTiling_.baseN;
    tilingData_.matmulTiling.baseK = basicTiling_.baseK;
    tilingData_.matmulTiling.isBias = inputParams_.hasBias ? 1UL : 0UL;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    CalculateNBufferNum4Perblock();
    return ge::GRAPH_SUCCESS;
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::CalculateNBufferNum4Perblock()
{
    tilingData_.matmulTiling.stepKa = basicTiling_.stepKa;
    tilingData_.matmulTiling.stepKb = basicTiling_.stepKb;
    uint64_t kAL1 = tilingData_.matmulTiling.stepKa * tilingData_.matmulTiling.baseK;
    uint64_t fourBufUsedL1Size =
        GetSizeWithDataType((basicTiling_.baseM + basicTiling_.baseN) * kAL1, inputParams_.aDtype) * L1_FOUR_BUFFER;
    if (tilingData_.matmulTiling.stepKa == tilingData_.matmulTiling.stepKb &&
        fourBufUsedL1Size <= aicoreParams_.l1Size && kAL1 * L1_TWO_BUFFER < inputParams_.kSize) {
        tilingData_.matmulTiling.nBufferNum = L1_FOUR_BUFFER;
    } else {
        tilingData_.matmulTiling.nBufferNum = L1_TWO_BUFFER;
    }
}

ge::graphStatus AdaptiveSlidingWindowPerblockBasicAPITiling::PostTiling()
{
    if (AdaptiveSlidingWindowTiling::PostTiling() != ge::GRAPH_SUCCESS) {
        OP_LOGE(inputParams_.opName, "Call AdaptiveSlidingWindowTiling PostTiling failed!");
        return ge::GRAPH_FAILED;
    }
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void *>(&tilingData_), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool AdaptiveSlidingWindowPerblockBasicAPITiling::AnalyseSlidingWinInfo()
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
    CalcTailBasicBlock();
    return true;
}

void AdaptiveSlidingWindowPerblockBasicAPITiling::SetTilingData()
{
    tilingData_.params.batchA = inputParams_.batchA;
    tilingData_.params.batchB = inputParams_.batchB;
    tilingData_.params.batchC = inputParams_.batchC;
    tilingData_.params.batchA1 = inputParams_.batchA1;
    tilingData_.params.batchA2 = inputParams_.batchA2;
    tilingData_.params.batchA3 = inputParams_.batchA3;
    tilingData_.params.batchA4 = inputParams_.batchA4;
    tilingData_.params.batchB1 = inputParams_.batchB1;
    tilingData_.params.batchB2 = inputParams_.batchB2;
    tilingData_.params.batchB3 = inputParams_.batchB3;
    tilingData_.params.batchB4 = inputParams_.batchB4;
    tilingData_.params.batchC1 = inputParams_.batchC1;
    tilingData_.params.batchC2 = inputParams_.batchC2;
    tilingData_.params.batchC3 = inputParams_.batchC3;
    tilingData_.params.batchC4 = inputParams_.batchC4;
    tilingData_.params.biasDtype = static_cast<uint32_t>(inputParams_.biasDtype);
    tilingData_.params.x1QuantMode = inputParams_.groupSizeM == 1UL ?
                                         static_cast<uint32_t>(optiling::BasicQuantMode::PERGROUP_MODE) :
                                         static_cast<uint32_t>(optiling::BasicQuantMode::PERBLOCK_MODE);
    tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERBLOCK_MODE);
    tilingData_.params.biasThreeDim = static_cast<uint32_t>(inputParams_.batchBias > 1U);
    tilingData_.adaptiveSlidingWin.mTailTile = adaptiveWin_.mTailTile;
    tilingData_.adaptiveSlidingWin.nTailTile = adaptiveWin_.nTailTile;
    tilingData_.adaptiveSlidingWin.mBaseTailSplitCnt = static_cast<uint32_t>(adaptiveWin_.mBaseTailSplitCnt);
    tilingData_.adaptiveSlidingWin.nBaseTailSplitCnt = static_cast<uint32_t>(adaptiveWin_.nBaseTailSplitCnt);
    tilingData_.adaptiveSlidingWin.mTailMain = static_cast<uint32_t>(adaptiveWin_.mTailMain);
    tilingData_.adaptiveSlidingWin.nTailMain = static_cast<uint32_t>(adaptiveWin_.nTailMain);
    tilingData_.params.groupSizeM = static_cast<uint32_t>(inputParams_.groupSizeM);
    tilingData_.params.groupSizeN = static_cast<uint32_t>(inputParams_.groupSizeN);
    tilingData_.params.groupSizeK = static_cast<uint32_t>(inputParams_.groupSizeK);
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantBatchMatmulV3, AdaptiveSlidingWindowPerblockBasicAPITiling, supportedNpuArch,
    TILING_PRIORITY);
}  // namespace optiling

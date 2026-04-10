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
 * \file adaptive_sliding_window_mx_basic_api_tiling.cpp
 * \brief
 */

#include "common/op_host/op_tiling/tiling_type.h"
#include "quant_batch_matmul_v3_checker.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_sliding_window_mx_basic_api_tiling.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

using namespace QuantBatchMatmulV3Arch35TilingKey;

namespace {
constexpr uint64_t AFULLLOAD_SINGLE_CORE_A_SCALER = 2UL;
constexpr uint64_t WINDOW_LEN = 4UL;

constexpr uint64_t CUBE_BLOCK = 16UL;
constexpr uint64_t L1_ALIGN_SIZE = 32UL;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32UL;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t NUM_HALF = 2;
constexpr uint32_t DATA_SIZE_L0C = 4;
constexpr uint64_t MTE2_MIN_LOAD_SIZE_V100 = 32768UL;
constexpr uint64_t L2_ALIGN_SIZE = 128UL;

constexpr uint32_t SCALER_FACTOR_MAX = 127;
constexpr uint32_t SCALER_FACTOR_MIN = 1;
constexpr uint32_t SCALER_FACTOR_DEFAULT = 1;

constexpr uint8_t L1_TWO_BUFFER = 2;
constexpr uint8_t L1_FOUR_BUFFER = 4;

constexpr uint32_t MX_GROUP_SIZE = 32;
constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};
}

namespace optiling {

AdaptiveSlidingWindowMXBasicAPITiling::AdaptiveSlidingWindowMXBasicAPITiling(gert::TilingContext *context)
    : AdaptiveSlidingWindowTiling(context), tilingData_(tilingDataSelf_)
{
    Reset();
}

AdaptiveSlidingWindowMXBasicAPITiling::AdaptiveSlidingWindowMXBasicAPITiling(
    gert::TilingContext *context, DequantBmm::QuantBatchMatmulV3BasicAPITilingData *out)
    : AdaptiveSlidingWindowTiling(context, nullptr), tilingData_(*out)
{
    Reset();
    InitCompileInfo();
    inputParams_.Reset();
}

void AdaptiveSlidingWindowMXBasicAPITiling::Reset()
{
    if (!isTilingOut_) {
        tilingData_ = DequantBmm::QuantBatchMatmulV3BasicAPITilingData();
        OP_TILING_CHECK(memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                                 0, context_->GetRawTilingData()->GetCapacity()) != EOK,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Fail to clear tiling data"), return);
    }
}

ge::graphStatus AdaptiveSlidingWindowMXBasicAPITiling::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);
    auto ret = QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
    return ret;
}

bool AdaptiveSlidingWindowMXBasicAPITiling::IsCapable()
{
    bool isMxfp8 = (inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2) &&
                   (inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.bDtype == ge::DT_FLOAT8_E5M2) &&
                   inputParams_.isMxPerGroup;
    bool isMxfp4 = inputParams_.isMxPerGroup && inputParams_.aDtype == ge::DT_FLOAT4_E2M1 &&
                   inputParams_.bDtype == ge::DT_FLOAT4_E2M1;
    return isMxfp8 || isMxfp4;
}

uint64_t AdaptiveSlidingWindowMXBasicAPITiling::GetBatchCoreCnt() const
{
    return inputParams_.batchC;
}

bool AdaptiveSlidingWindowMXBasicAPITiling::CheckDtype() const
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

bool AdaptiveSlidingWindowMXBasicAPITiling::CheckShape(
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

bool AdaptiveSlidingWindowMXBasicAPITiling::CalcBasicBlock()
{
    adaptiveWin_.baseM = std::min(inputParams_.mSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    adaptiveWin_.baseM =
        !inputParams_.transA ?
            ops::CeilAlign(adaptiveWin_.baseM, CUBE_BLOCK) :
            ops::CeilAlign(adaptiveWin_.baseM, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype));
    adaptiveWin_.baseN = std::min(inputParams_.nSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    adaptiveWin_.baseN =
        inputParams_.transB ?
            ops::CeilAlign(adaptiveWin_.baseN, CUBE_BLOCK) :
            ops::CeilAlign(adaptiveWin_.baseN, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.bDtype));
    uint64_t baseKDefaultSize =
        static_cast<uint64_t>(GetShapeWithDataType(BASIC_BLOCK_SIZE_128, inputParams_.aDtype));
    adaptiveWin_.baseK = ops::CeilAlign(
        std::min(baseKDefaultSize, inputParams_.kSize),
        static_cast<uint64_t>(MXFP_DIVISOR_SIZE));

    uint64_t oriBlock = GetBatchCoreCnt() * ops::CeilDiv(inputParams_.mSize, adaptiveWin_.baseM) *
                        ops::CeilDiv(inputParams_.nSize, adaptiveWin_.baseN);
    if (oriBlock < aicoreParams_.aicNum) {
        AdjustBasicBlock();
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

void AdaptiveSlidingWindowMXBasicAPITiling::CalL1Tiling()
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

    if (isAFullLoad_) {
        CalL1TilingDepthAfullload(leftL1Size);
    } else {
        CalL1TilingDepthNotfullload(leftL1Size);
    }
}

void AdaptiveSlidingWindowMXBasicAPITiling::CalL1TilingDepthAfullload(uint64_t leftL1Size)
{
    basicTiling_.stepKa = ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK));
    basicTiling_.depthA1 = basicTiling_.stepKa;

    uint64_t singleCoreASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.singleCoreK, inputParams_.aDtype);
    uint64_t leftL1SizeAfterFullA = leftL1Size - ops::CeilAlign(singleCoreASize, L1_ALIGN_SIZE);
    uint64_t basebSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);

    uint64_t singleCoreScaleASize = GetSizeWithDataType(
        basicTiling_.singleCoreM *
            ops::CeilAlign(
                ops::CeilDiv(static_cast<uint64_t>(basicTiling_.singleCoreK), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE),
        inputParams_.perTokenScaleDtype);
    basicTiling_.scaleFactorA = 1U;
    leftL1SizeAfterFullA -= ops::CeilAlign(singleCoreScaleASize, L1_ALIGN_SIZE);
    basicTiling_.depthB1 = GetDepthB1AfullLoad(leftL1SizeAfterFullA);
    basicTiling_.stepKb = basicTiling_.depthB1 == 1U ? basicTiling_.depthB1 : basicTiling_.depthB1 / DB_SIZE;
    basicTiling_.scaleFactorB = GetScaleFactorBAfullLoad(
        leftL1SizeAfterFullA - ops::CeilAlign(basicTiling_.depthB1 * basebSize, L1_ALIGN_SIZE));
    basicTiling_.stepKb = basicTiling_.depthB1 == 1U ? basicTiling_.depthB1 : basicTiling_.depthB1 / DB_SIZE;
}

void AdaptiveSlidingWindowMXBasicAPITiling::CalL1TilingDepthNotfullload(uint64_t leftL1Size)
{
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
}

void AdaptiveSlidingWindowMXBasicAPITiling::CalStepKs()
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

uint64_t AdaptiveSlidingWindowMXBasicAPITiling::GetDepthB1AfullLoad(uint64_t leftSize)
{
    uint64_t stepKbBase = 1UL;
    if (inputParams_.transB) {
        uint64_t singleBaseKSize = GetSizeWithDataType(basicTiling_.baseK, inputParams_.bDtype);
        if (singleBaseKSize < L2_ALIGN_SIZE) {
            stepKbBase = ops::CeilDiv(L2_ALIGN_SIZE, singleBaseKSize);
        }
    }

    uint64_t scaleBBaseK = ops::CeilAlign(
        ops::CeilDiv(static_cast<uint64_t>(basicTiling_.baseK), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE);
    uint64_t basebSize =
        GetSizeWithDataType(basicTiling_.baseN * (basicTiling_.baseK + scaleBBaseK) * stepKbBase, inputParams_.bDtype);
    uint64_t stepKbBaseScale = 1UL;
    if (leftSize >= MTE2_MIN_LOAD_SIZE_V100 * DB_SIZE) {
        stepKbBaseScale = ops::CeilDiv(MTE2_MIN_LOAD_SIZE_V100, basebSize);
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

uint64_t AdaptiveSlidingWindowMXBasicAPITiling::GetScaleFactorBAfullLoad(uint64_t leftSize)
{
    uint64_t baseScaleBSize = GetSizeWithDataType(
        basicTiling_.baseN *
            ops::CeilAlign(
                ops::CeilDiv(static_cast<uint64_t>(basicTiling_.baseK), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE),
        inputParams_.scaleDtype);

    uint64_t scaleFactorBBase = 1UL;
    if (inputParams_.transB) {
        uint64_t singleScaleBBasekSize = GetSizeWithDataType(
            ops::CeilAlign(
                ops::CeilDiv(static_cast<uint64_t>(basicTiling_.baseK), MX_GROUP_SIZE), MXFP_MULTI_BASE_SIZE),
            inputParams_.scaleDtype);
        if (singleScaleBBasekSize < L2_ALIGN_SIZE) {
            scaleFactorBBase = ops::CeilDiv(L2_ALIGN_SIZE, singleScaleBBasekSize);
        }
    }

    uint64_t scaleFactorBMaxFromK =
        inputParams_.kSize / static_cast<uint64_t>(basicTiling_.stepKb * basicTiling_.baseK);
    scaleFactorBMaxFromK = std::min(static_cast<uint64_t>(SCALER_FACTOR_MAX), scaleFactorBMaxFromK);
    scaleFactorBMaxFromK = std::max(static_cast<uint64_t>(SCALER_FACTOR_MIN), scaleFactorBMaxFromK);

    uint64_t scaleFactorB = 1;
    uint64_t scaleFactorBMax =
        std::min(MTE2_MIN_LOAD_SIZE_V100 * DB_SIZE, leftSize) / (baseScaleBSize * basicTiling_.depthB1);
    if (scaleFactorBMax != 0 && scaleFactorBBase != 0) {
        if (scaleFactorBBase <= scaleFactorBMaxFromK && scaleFactorBMax >= scaleFactorBBase) {
            scaleFactorB = std::min(scaleFactorBMax / scaleFactorBBase * scaleFactorBBase, scaleFactorBMaxFromK);
        } else {
            scaleFactorB = std::min(scaleFactorBMax, scaleFactorBMaxFromK);
        }
    }

    return scaleFactorB;
}

ge::graphStatus AdaptiveSlidingWindowMXBasicAPITiling::DoOpTiling()
{
    if (!CheckCoreNum()) {
        OP_LOGE(inputParams_.opName, "CheckCoreNum fail.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(inputParams_.opName, "DoOpTiling of adaptive sliding window mx basic api tiling strategy.");
    if (!AnalyseSlidingWinInfo()) {
        OP_LOGE(inputParams_.opName, "DoOpTiling fail");
        return ge::GRAPH_FAILED;
    }
    CalL1Tiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveSlidingWindowMXBasicAPITiling::DoLibApiTiling()
{
    tilingData_.matmulTiling.m = inputParams_.mSize;
    tilingData_.matmulTiling.n = inputParams_.nSize;
    tilingData_.matmulTiling.k = inputParams_.kSize;

    tilingData_.matmulTiling.baseM = basicTiling_.baseM;
    tilingData_.matmulTiling.baseN = basicTiling_.baseN;
    tilingData_.matmulTiling.baseK = basicTiling_.baseK;
    tilingData_.matmulTiling.isBias = inputParams_.hasBias ? 1UL : 0UL;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);

    tilingData_.matmulTiling.scaleKL1 =
        std::min(basicTiling_.scaleFactorA * basicTiling_.stepKa * basicTiling_.baseK,
                 basicTiling_.scaleFactorB * basicTiling_.stepKb * basicTiling_.baseK);
    CalculateNBufferNum4MX();
    if (basicTiling_.scaleFactorA >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorA <= SCALER_FACTOR_MAX &&
        basicTiling_.scaleFactorB >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorB <= SCALER_FACTOR_MAX) {
        tilingData_.matmulTiling.scaleFactorA = basicTiling_.scaleFactorA;
        tilingData_.matmulTiling.scaleFactorB = basicTiling_.scaleFactorB;
    } else {
        tilingData_.matmulTiling.scaleFactorA = SCALER_FACTOR_DEFAULT;
        tilingData_.matmulTiling.scaleFactorB = SCALER_FACTOR_DEFAULT;
    }
    return ge::GRAPH_SUCCESS;
}

void AdaptiveSlidingWindowMXBasicAPITiling::CalculateNBufferNum4MX()
{
    tilingData_.matmulTiling.stepKa = std::min(basicTiling_.stepKa, basicTiling_.stepKb);
    tilingData_.matmulTiling.stepKb = tilingData_.matmulTiling.stepKa;
    uint64_t kL1 = tilingData_.matmulTiling.stepKa * tilingData_.matmulTiling.baseK;
    uint64_t usedL1Size = GetSizeWithDataType(basicTiling_.baseN * kL1, inputParams_.bDtype) * L1_FOUR_BUFFER;
    usedL1Size += GetSizeWithDataType(
                    basicTiling_.baseN * ops::CeilDiv(tilingData_.matmulTiling.scaleKL1, MX_GROUP_SIZE),
                    inputParams_.scaleDtype) *
                L1_TWO_BUFFER;
    if (inputParams_.hasBias) {
        usedL1Size += GetSizeWithDataType(basicTiling_.baseN, inputParams_.biasDtype) * L1_TWO_BUFFER;
    }
    if (isAFullLoad_) {
        uint64_t scaleK = ops::CeilDiv(inputParams_.kSize, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        uint64_t kAligned = ops::CeilAlign(inputParams_.kSize, MXFP_DIVISOR_SIZE);
        usedL1Size += GetSizeWithDataType(basicTiling_.baseM * kAligned, inputParams_.aDtype) +
                      GetSizeWithDataType(basicTiling_.baseM * scaleK, inputParams_.perTokenScaleDtype);
    } else {
        usedL1Size += GetSizeWithDataType(basicTiling_.baseM * kL1, inputParams_.aDtype) * L1_FOUR_BUFFER;
        usedL1Size += GetSizeWithDataType(
                        basicTiling_.baseM * ops::CeilDiv(tilingData_.matmulTiling.scaleKL1, MX_GROUP_SIZE),
                        inputParams_.perTokenScaleDtype) *
                    L1_TWO_BUFFER;
    }
    tilingData_.matmulTiling.nBufferNum = usedL1Size < aicoreParams_.l1Size ? L1_FOUR_BUFFER : L1_TWO_BUFFER;
}

uint64_t AdaptiveSlidingWindowMXBasicAPITiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(
        static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB), GetBiasMode(),
        GetKernelType());
}

ge::graphStatus AdaptiveSlidingWindowMXBasicAPITiling::PostTiling()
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

bool AdaptiveSlidingWindowMXBasicAPITiling::AnalyseSlidingWinInfo()
{
    if (!CalcBasicBlock()) {
        OP_LOGE(inputParams_.opName, "inappropriate basicBlock");
        return false;
    }
    adaptiveWin_.mBlockCnt = ops::CeilDiv(inputParams_.mSize, adaptiveWin_.baseM);
    adaptiveWin_.nBlockCnt = ops::CeilDiv(inputParams_.nSize, adaptiveWin_.baseN);
    adaptiveWin_.totalBlockCnt = GetBatchCoreCnt() * adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt;
    adaptiveWin_.mTail = inputParams_.mSize - (adaptiveWin_.mBlockCnt - 1UL) * adaptiveWin_.baseM;
    adaptiveWin_.nTail = inputParams_.nSize - (adaptiveWin_.nBlockCnt - 1UL) * adaptiveWin_.baseN;
    adaptiveWin_.totalWinCnt = ops::CeilDiv(adaptiveWin_.totalBlockCnt, aicoreParams_.aicNum);
    adaptiveWin_.tailWinBlockCnt = adaptiveWin_.totalBlockCnt % aicoreParams_.aicNum;

    AdaptiveSlidingWindowTiling::LoadBalanceDataReset();
    if (!AdaptiveSlidingWindowTiling::OptimizeEdgeBasicBlock()) {
        OP_LOGE(inputParams_.opName, "OptimizeEdgeBasicBlock fail");
        return false;
    }
    IsAFullLoad();
    if (adaptiveWin_.useTailWinLogic) {
        if (isAFullLoad_) {
            AdaptiveSlidingWindowTiling::CalcTailBasicBlockAfullLoad();
        } else {
            AdaptiveSlidingWindowTiling::CalcTailBasicBlock();
        }
    }
    return true;
}

void AdaptiveSlidingWindowMXBasicAPITiling::IsAFullLoad()
{
    uint64_t realBaseMSize = adaptiveWin_.mBaseTailSplitCnt == 1UL ? adaptiveWin_.baseM : adaptiveWin_.mTailMain;
    uint64_t singleCoreASize = GetSizeWithDataType(realBaseMSize * inputParams_.kSize, inputParams_.aDtype);
    isAFullLoad_ = singleCoreASize <= aicoreParams_.l1Size / AFULLLOAD_SINGLE_CORE_A_SCALER &&
                   adaptiveWin_.mBlockCnt < WINDOW_LEN && aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0 &&
                   adaptiveWin_.totalBlockCnt > aicoreParams_.aicNum && inputParams_.batchC == 1;
    if (isAFullLoad_ && adaptiveWin_.baseM != realBaseMSize) {
        adaptiveWin_.baseM = realBaseMSize;
        adaptiveWin_.mBaseTailSplitCnt = 1UL;
        adaptiveWin_.mTailMain = 0UL;
    }
}

void AdaptiveSlidingWindowMXBasicAPITiling::SetTilingData()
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
    tilingData_.params.x1QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::MX_PERGROUP_MODE);
    tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::MX_PERGROUP_MODE);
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
    QuantBatchMatmulV3, AdaptiveSlidingWindowMXBasicAPITiling, supportedNpuArch, strategy::MX_BASIC_API_ASW);
}  // namespace optiling

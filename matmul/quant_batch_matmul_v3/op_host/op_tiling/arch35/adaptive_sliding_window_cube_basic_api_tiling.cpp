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
 * \file adaptive_sliding_window_cube_basic_api_tiling.cpp
 * \brief
 */

#include <algorithm>

#include "common/op_host/op_tiling/tiling_type_mm.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_sliding_window_cube_basic_api_tiling.h"
#include "base_block_calculator.h"
#include "l1_tiling_data_calculator.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

namespace {
constexpr uint32_t STEP_K_TWO = 2U;
// The operand whose larger K tile is flattened needs roughly 128 KiB of in-flight payload to amortize the extra
// GM-to-L1 copy issue/synchronization cost. Deeper buffering lowers the required payload of one buffer proportionally.
constexpr uint64_t MTE2_PIPELINE_PAYLOAD_BYTES = 128UL * 1024UL;
// Keep A full-load if repeated A reads exceed this share of estimated non-full-load A/B traffic.
constexpr double REPEAT_A_LOAD_RATIO_THRESHOLD = 0.20;
constexpr double MTE2_BW_UTILIZATION = 0.9;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510),
                                               static_cast<int32_t>(NpuArch::DAV_RESV)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::CUBE_BASIC_API_ASW;

uint64_t GetSingleRoundTailSplitBase(uint64_t axisSize, uint64_t baseSize, uint64_t tailTile, uint64_t alignSize)
{
    if (tailTile <= 1UL) {
        return baseSize;
    }
    uint64_t splitBase = ops::CeilDiv(std::min(axisSize, baseSize), tailTile);
    return ops::CeilAlign(splitBase, alignSize);
}
} // namespace

namespace optiling {

AdaptiveSlidingWindowCubeBasicAPITiling::AdaptiveSlidingWindowCubeBasicAPITiling(gert::TilingContext* context)
    : AdaptiveSlidingWindowTiling(context), tilingData_(tilingDataSelf_)
{
    AdaptiveSlidingWindowCubeBasicAPITiling::ResetTilingData();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);
}

AdaptiveSlidingWindowCubeBasicAPITiling::AdaptiveSlidingWindowCubeBasicAPITiling(
    gert::TilingContext* context, DequantBmm::QuantBatchMatmulV3BasicAPITilingData* out)
    : AdaptiveSlidingWindowTiling(context, nullptr), tilingData_(*out)
{
    AdaptiveSlidingWindowCubeBasicAPITiling::ResetTilingData();
    InitCompileInfo();
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);
}

void AdaptiveSlidingWindowCubeBasicAPITiling::ResetTilingData()
{
    AdaptiveSlidingWindowTiling::ResetTilingData();
    if (!isTilingOut_) {
        tilingData_ = DequantBmm::QuantBatchMatmulV3BasicAPITilingData();
    }
    withoutBatchTilingData_ = DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData();
    useWithoutBatchTilingData_ = false;
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::IsWithoutBatchTilingData() const
{
    // return compileInfo_.npuArch == NpuArch::DAV_3510 && IsTensorApiEnabled() && inputParams_.batchC == 1UL;
    return false;
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::IsCapable()
{
    // Mandatory input descs have been validated by GetShapeAttrsInfo before IsCapable.
    if (compileInfo_.npuArch == NpuArch::DAV_RESV) {
        return inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT8 &&
               inputParams_.bFormat == ge::FORMAT_ND;
    }
    isSupportS4S4_ = inputParams_.aDtype == ge::DT_INT4 && inputParams_.bDtype == ge::DT_INT4 &&
                     !compileInfo_.supportMmadS8S4;
    const auto originADtype = inputParams_.aDtype;
    const auto originBDtype = inputParams_.bDtype;
    if (isSupportS4S4_) {
        inputParams_.aDtype = ge::DT_INT8;
        inputParams_.bDtype = ge::DT_INT8;
    }
    bool isCubeBasicApiCapable = IsCubeBasicApiCapable(inputParams_);
    bool isFp8OrHif8TTBiasMix = IsFp8OrHif8TTFloatBiasMix(inputParams_);
    bool capable = !isFp8OrHif8TTBiasMix && ((isCubeBasicApiCapable && inputParams_.bFormat == ge::FORMAT_ND) ||
                                             IsWeightNzNonMxCubeBasicApiCapable(inputParams_));
    if (!capable && isSupportS4S4_) {
        inputParams_.aDtype = originADtype;
        inputParams_.bDtype = originBDtype;
    }
    return capable;
}

ge::graphStatus AdaptiveSlidingWindowCubeBasicAPITiling::GetWorkspaceSize()
{
    workspaceSize_ = inputParams_.libApiWorkSpaceSize;
    if (isSupportS4S4_) {
        uint64_t aInt8Size = inputParams_.batchC * inputParams_.mSize * inputParams_.kSize;
        uint64_t bInt8Size = inputParams_.kSize * inputParams_.nSize;
        workspaceSize_ += ops::CeilAlign(aInt8Size, qmmv3_tiling_const::BASIC_BLOCK_SIZE_128) +
                          ops::CeilAlign(bInt8Size, qmmv3_tiling_const::BASIC_BLOCK_SIZE_128);
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::GetBatchCoreCnt() const { return inputParams_.batchC; }

const void* AdaptiveSlidingWindowCubeBasicAPITiling::GetTilingData() const
{
    return useWithoutBatchTilingData_ ? static_cast<const void*>(&withoutBatchTilingData_) :
                                        static_cast<const void*>(&tilingData_);
}

uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::GetKernelType() const
{
    if (isAFullLoad_) {
        return static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI);
    }
    if (compileInfo_.npuArch == NpuArch::DAV_RESV && isBFullLoad_) {
        return static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI);
    }
    return static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI);
}

uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::GetApiLevel(NpuArch npuArch) const
{
    switch (npuArch) {
        case NpuArch::DAV_3510: {
            const bool tensorApiEnabled = IsTensorApiEnabled();
            if (inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ && !tensorApiEnabled) {
                return static_cast<uint64_t>(QMMApiLevel::HIGH_LEVEL);
            }
            return tensorApiEnabled ? static_cast<uint64_t>(QMMApiLevel::BLAZE_LEVEL) :
                                      static_cast<uint64_t>(QMMApiLevel::BASIC_LEVEL);
        }
        case NpuArch::DAV_RESV:
            if (inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT8 &&
                inputParams_.bFormat == ge::FORMAT_ND) {
                return static_cast<uint64_t>(QMMApiLevel::BASIC_LEVEL);
            }
            return static_cast<uint64_t>(QMMApiLevel::HIGH_LEVEL);
        default:
            return static_cast<uint64_t>(QMMApiLevel::HIGH_LEVEL);
    }
}

uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::GetBatchMode() const
{
    return IsWithoutBatchTilingData() ? static_cast<uint64_t>(BatchMode::WITHOUT_BATCH) :
                                        static_cast<uint64_t>(BatchMode::WITH_BATCH);
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::CalcBasicBlock()
{
    if (compileInfo_.npuArch != NpuArch::DAV_3510) {
        return AdaptiveSlidingWindowTiling::CalcBasicBlock();
    }
    BaseBlockMode mode = compileInfo_.supportMmadS8S4 ? BaseBlockMode::MMAD_S8S4 : BaseBlockMode::CUBE_BASIC;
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

bool AdaptiveSlidingWindowCubeBasicAPITiling::CalL1Tiling()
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
    basicTiling_.dbL0c = ((basicTiling_.baseM * basicTiling_.baseN * qmmv3_tiling_const::DATA_SIZE_L0C *
                               qmmv3_tiling_const::DOUBLE_BUFFER_NUM <=
                           aicoreParams_.l0cSize) &&
                          CheckBiasAndScale(basicTiling_.baseN, qmmv3_tiling_const::DOUBLE_BUFFER_NUM)) ?
                             qmmv3_tiling_const::DOUBLE_BUFFER_NUM :
                             1U;

    L1TilingMode mode = L1TilingMode::DEFAULT;
    if (isAFullLoad_) {
        mode = L1TilingMode::A_L1_FULL_LOAD;
    } else if (isBFullLoad_) {
        mode = L1TilingMode::B_L1_FULL_LOAD;
    } else if (compileInfo_.npuArch == NpuArch::DAV_RESV) {
        mode = L1TilingMode::PASS_OPTIMIZED;
    }
    L1TilingDataCalculator l1Calculator(inputParams_, compileInfo_, basicTiling_.baseM, basicTiling_.baseN,
                                        basicTiling_.baseK);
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

ge::graphStatus AdaptiveSlidingWindowCubeBasicAPITiling::DoLibApiTiling()
{
    tilingData_.matmulTiling.m = inputParams_.mSize;
    tilingData_.matmulTiling.n = inputParams_.nSize;
    tilingData_.matmulTiling.k = inputParams_.kSize;

    tilingData_.matmulTiling.baseM = basicTiling_.baseM;
    tilingData_.matmulTiling.baseN = basicTiling_.baseN;
    tilingData_.matmulTiling.baseK = basicTiling_.baseK;
    tilingData_.matmulTiling.isBias = inputParams_.hasBias ? 1UL : 0UL;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    CalculateNBufferNum();
    if (useWithoutBatchTilingData_) {
        SetWithoutBatchTilingData();
    }
    return ge::GRAPH_SUCCESS;
}

void AdaptiveSlidingWindowCubeBasicAPITiling::CalculateNBufferNum()
{
    if (compileInfo_.npuArch != NpuArch::DAV_3510) {
        CalculateLegacyNBufferNum();
        return;
    }

    const uint64_t currentKAL1 = static_cast<uint64_t>(basicTiling_.stepKa) * tilingData_.matmulTiling.baseK;
    const uint64_t currentKBL1 = static_cast<uint64_t>(basicTiling_.stepKb) * tilingData_.matmulTiling.baseK;
    const uint32_t stepK = std::min(basicTiling_.stepKa, basicTiling_.stepKb);
    const uint64_t currentKL1 = isAFullLoad_ ? currentKBL1 :
                                               static_cast<uint64_t>(stepK) * tilingData_.matmulTiling.baseK;
    const CubeL1EstimateParams currentParams = BuildL1EstimateParams(currentKL1);
    const bool isCurrentTwoBufferNotOverK = currentKL1 * qmmv3_tiling_const::L1_TWO_BUFFER < inputParams_.kSize;
    if (CanFitL1BufferNum(currentParams, qmmv3_tiling_const::L1_FOUR_BUFFER) &&
        !ShouldKeepAsymmetricTwoBuffer(currentKAL1, currentKBL1, currentParams, qmmv3_tiling_const::L1_FOUR_BUFFER)) {
        ApplyMultiBufferL1Tiling(currentParams, qmmv3_tiling_const::L1_FOUR_BUFFER);
        return;
    }

    const uint64_t stepKTwoKL1 = static_cast<uint64_t>(STEP_K_TWO) * tilingData_.matmulTiling.baseK;
    const bool canReduceStepK = isCurrentTwoBufferNotOverK && (stepK == 3U || stepK == 4U) &&
                                CanReduceStepKToTwo(stepKTwoKL1);
    CubeL1EstimateParams stepKTwoParams = currentParams;
    if (canReduceStepK) {
        stepKTwoParams = BuildL1EstimateParams(stepKTwoKL1);
        if (CanFitL1BufferNum(stepKTwoParams, qmmv3_tiling_const::L1_FOUR_BUFFER) &&
            !ShouldKeepAsymmetricTwoBuffer(currentKAL1, currentKBL1, stepKTwoParams,
                                           qmmv3_tiling_const::L1_FOUR_BUFFER)) {
            ApplyMultiBufferL1Tiling(stepKTwoParams, qmmv3_tiling_const::L1_FOUR_BUFFER);
            return;
        }
    }

    const bool canUseCurrentThreeBuffer = isAFullLoad_ ||
                                          (isCurrentTwoBufferNotOverK &&
                                           IsCubeMte2Bound(
                                               qmmv3_tiling_const::ASCEND_950_MAX_HBM_BW_TBPS * MTE2_BW_UTILIZATION,
                                               qmmv3_tiling_const::ASCEND_950_MAX_L2_BW_TBPS * MTE2_BW_UTILIZATION));
    if (canUseCurrentThreeBuffer && CanFitL1BufferNum(currentParams, qmmv3_tiling_const::L1_THREE_BUFFER) &&
        !ShouldKeepAsymmetricTwoBuffer(currentKAL1, currentKBL1, currentParams, qmmv3_tiling_const::L1_THREE_BUFFER)) {
        ApplyMultiBufferL1Tiling(currentParams, qmmv3_tiling_const::L1_THREE_BUFFER);
        return;
    }
    if (canReduceStepK && canUseCurrentThreeBuffer &&
        CanFitL1BufferNum(stepKTwoParams, qmmv3_tiling_const::L1_THREE_BUFFER) &&
        !ShouldKeepAsymmetricTwoBuffer(currentKAL1, currentKBL1, stepKTwoParams, qmmv3_tiling_const::L1_THREE_BUFFER)) {
        ApplyMultiBufferL1Tiling(stepKTwoParams, qmmv3_tiling_const::L1_THREE_BUFFER);
        return;
    }

    tilingData_.matmulTiling.kAL1 = static_cast<uint32_t>(currentKAL1);
    tilingData_.matmulTiling.kBL1 = static_cast<uint32_t>(currentKBL1);
    tilingData_.matmulTiling.nBufferNum = qmmv3_tiling_const::L1_TWO_BUFFER;
}

void AdaptiveSlidingWindowCubeBasicAPITiling::CalculateLegacyNBufferNum()
{
    tilingData_.matmulTiling.kAL1 = basicTiling_.stepKa * tilingData_.matmulTiling.baseK;
    tilingData_.matmulTiling.kBL1 = basicTiling_.stepKb * tilingData_.matmulTiling.baseK;
    uint64_t kL1 = 0;
    if (isAFullLoad_) {
        kL1 = basicTiling_.stepKb * tilingData_.matmulTiling.baseK;
    } else {
        uint64_t stepK = std::min(basicTiling_.stepKa, basicTiling_.stepKb);
        kL1 = stepK * tilingData_.matmulTiling.baseK;
    }
    uint64_t usedL1Size = 0UL;
    if (isBFullLoad_) {
        uint64_t kAligned = ops::CeilAlign(inputParams_.kSize, inputParams_.transB ?
                                                                   qmmv3_tiling_const::CUBE_REDUCE_BLOCK :
                                                                   qmmv3_tiling_const::CUBE_BLOCK);
        usedL1Size = GetSizeWithDataType(basicTiling_.baseN * kAligned, inputParams_.bDtype);
    } else {
        usedL1Size = GetSizeWithDataType(basicTiling_.baseN * kL1, inputParams_.bDtype) *
                     qmmv3_tiling_const::L1_FOUR_BUFFER;
    }
    if (inputParams_.isPerChannel) {
        usedL1Size += GetSizeWithDataType(basicTiling_.baseN, inputParams_.scaleDtype) *
                      qmmv3_tiling_const::L1_TWO_BUFFER;
    }
    if (inputParams_.hasBias) {
        usedL1Size += GetSizeWithDataType(basicTiling_.baseN, inputParams_.biasDtype) *
                      qmmv3_tiling_const::L1_TWO_BUFFER;
    }
    if (isAFullLoad_) {
        uint64_t kAligned = ops::CeilAlign(inputParams_.kSize, !inputParams_.transA ?
                                                                   qmmv3_tiling_const::CUBE_REDUCE_BLOCK :
                                                                   qmmv3_tiling_const::CUBE_BLOCK);
        usedL1Size += GetSizeWithDataType(basicTiling_.baseM * kAligned, inputParams_.aDtype);
    } else {
        usedL1Size += GetSizeWithDataType(basicTiling_.baseM * kL1, inputParams_.aDtype) *
                      qmmv3_tiling_const::L1_FOUR_BUFFER;
    }
    tilingData_.matmulTiling.nBufferNum = usedL1Size <= aicoreParams_.l1Size ? qmmv3_tiling_const::L1_FOUR_BUFFER :
                                                                               qmmv3_tiling_const::L1_TWO_BUFFER;
    if (tilingData_.matmulTiling.nBufferNum == qmmv3_tiling_const::L1_FOUR_BUFFER) {
        tilingData_.matmulTiling.kAL1 = std::min(basicTiling_.stepKa, basicTiling_.stepKb) *
                                        tilingData_.matmulTiling.baseK;
        tilingData_.matmulTiling.kBL1 = tilingData_.matmulTiling.kAL1;
    }
}

AdaptiveSlidingWindowCubeBasicAPITiling::CubeL1EstimateParams
AdaptiveSlidingWindowCubeBasicAPITiling::BuildL1EstimateParams(uint64_t kL1) const
{
    return {kL1, tilingData_.matmulTiling.baseM, tilingData_.matmulTiling.baseN, isAFullLoad_};
}

void AdaptiveSlidingWindowCubeBasicAPITiling::ApplyMultiBufferL1Tiling(const CubeL1EstimateParams& params,
                                                                       uint32_t l1BufferNum)
{
    tilingData_.matmulTiling.kAL1 = static_cast<uint32_t>(params.kL1);
    tilingData_.matmulTiling.kBL1 = tilingData_.matmulTiling.kAL1;
    tilingData_.matmulTiling.nBufferNum = static_cast<uint8_t>(l1BufferNum);
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::ShouldKeepAsymmetricTwoBuffer(uint64_t currentKAL1, uint64_t currentKBL1,
                                                                            const CubeL1EstimateParams& candidateParams,
                                                                            uint32_t candidateBufferNum) const
{
    // Only the two-buffer kernel preserves independent A/B K tiles. Multi-buffer kernels flatten both sides to the
    // candidate K tile, so protect this path only when there is an actual asymmetric traversal to lose.
    if (isAFullLoad_ || candidateBufferNum <= qmmv3_tiling_const::L1_TWO_BUFFER || currentKAL1 == currentKBL1) {
        return false;
    }

    const bool isAFragmented = currentKAL1 > currentKBL1;
    const uint64_t currentLargeK = std::min(inputParams_.kSize, isAFragmented ? currentKAL1 : currentKBL1);
    const uint64_t candidateK = std::min(inputParams_.kSize, candidateParams.kL1);
    if (candidateK == 0UL || candidateK >= currentLargeK ||
        ops::CeilDiv(inputParams_.kSize, candidateK) <= ops::CeilDiv(inputParams_.kSize, currentLargeK)) {
        return false;
    }

    const uint64_t tileM = std::min(inputParams_.mSize, candidateParams.baseM);
    const uint64_t tileN = std::min(inputParams_.nSize, candidateParams.baseN);
    // The smaller-K operand remains the streaming side of the asymmetric traversal. A short physical burst on that
    // side cannot be hidden well merely by adding L1 stages. Use the normalized physical M/N tile here.
    const uint64_t streamingBurstElements = isAFragmented ? (inputParams_.transB ? candidateK : tileN) :
                                                            (inputParams_.transA ? tileM : candidateK);
    const ge::DataType streamingDtype = isAFragmented ? inputParams_.bDtype : inputParams_.aDtype;
    const uint64_t streamingBurstBytes = GetSizeWithDataType(streamingBurstElements, streamingDtype);
    if (streamingBurstBytes >= qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE) {
        return false;
    }

    const uint64_t minTilePayload = ops::CeilDiv(MTE2_PIPELINE_PAYLOAD_BYTES,
                                                 static_cast<uint64_t>(candidateBufferNum));
    const uint64_t fragmentedTileBytes = isAFragmented ? GetSizeWithDataType(tileM * candidateK, inputParams_.aDtype) :
                                                         GetSizeWithDataType(tileN * candidateK, inputParams_.bDtype);
    // Require the operand fragmented by K flattening to cross the proportional pipeline knee before accepting the
    // extra copy rounds. Aggregate A+B bytes are not sufficient when the streaming side also consists of tiny bursts.
    return fragmentedTileBytes < minTilePayload;
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::CanReduceStepKToTwo(uint64_t stepKTwoKL1) const
{
    const bool isAInnerKAligned = inputParams_.transA || GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype) %
                                                                 qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE ==
                                                             0UL;
    const bool isBInnerKAligned = !inputParams_.transB || GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype) %
                                                                  qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE ==
                                                              0UL;
    const bool isStepKTwoAInnerKAligned = inputParams_.transA || GetSizeWithDataType(stepKTwoKL1, inputParams_.aDtype) %
                                                                         qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 ==
                                                                     0UL;
    const bool isStepKTwoBInnerKAligned = !inputParams_.transB ||
                                          GetSizeWithDataType(stepKTwoKL1, inputParams_.bDtype) %
                                                  qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 ==
                                              0UL;
    return isAInnerKAligned && isBInnerKAligned && isStepKTwoAInnerKAligned && isStepKTwoBInnerKAligned;
}

uint32_t AdaptiveSlidingWindowCubeBasicAPITiling::SelectL1BufferNum(const CubeL1EstimateParams& params) const
{
    if (CanFitL1BufferNum(params, qmmv3_tiling_const::L1_FOUR_BUFFER)) {
        return qmmv3_tiling_const::L1_FOUR_BUFFER;
    }
    const bool canUseThreeBuffer = params.isAFullLoad ||
                                   (params.kL1 * qmmv3_tiling_const::L1_TWO_BUFFER < inputParams_.kSize &&
                                    IsCubeMte2Bound(
                                        qmmv3_tiling_const::ASCEND_950_MAX_HBM_BW_TBPS * MTE2_BW_UTILIZATION,
                                        qmmv3_tiling_const::ASCEND_950_MAX_L2_BW_TBPS * MTE2_BW_UTILIZATION));
    if (canUseThreeBuffer && CanFitL1BufferNum(params, qmmv3_tiling_const::L1_THREE_BUFFER)) {
        return qmmv3_tiling_const::L1_THREE_BUFFER;
    }
    return qmmv3_tiling_const::L1_TWO_BUFFER;
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::CanFitL1BufferNum(const CubeL1EstimateParams& params,
                                                                uint32_t l1BufferNum) const
{
    if (l1BufferNum == qmmv3_tiling_const::L1_THREE_BUFFER && !IsTensorApiEnabled()) {
        return false;
    }
    return CalcUsedL1Size(params, l1BufferNum) <= aicoreParams_.l1Size;
}

uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::CalcUsedL1Size(const CubeL1EstimateParams& params,
                                                                 uint32_t l1BufferNum) const
{
    const uint64_t bL1OneBuffer = GetSizeWithDataType(params.baseN * params.kL1, inputParams_.bDtype);
    // TT passes a scalar scale directly to Fixpipe. TC keeps baseN scale values in each of its two scale slots.
    const uint64_t scaleL1OneBuffer = inputParams_.isPerChannel ?
                                          GetSizeWithDataType(params.baseN, inputParams_.scaleDtype) :
                                          0UL;
    const uint64_t biasL1OneBuffer = inputParams_.hasBias ? GetSizeWithDataType(params.baseN, inputParams_.biasDtype) :
                                                            0UL;
    const uint64_t aL1OneBuffer = params.isAFullLoad ?
                                      CalcAFullLoadL1Size(params.baseM) :
                                      GetSizeWithDataType(params.baseM * params.kL1, inputParams_.aDtype);
    return bL1OneBuffer * l1BufferNum + scaleL1OneBuffer * qmmv3_tiling_const::L1_TWO_BUFFER +
           biasL1OneBuffer * qmmv3_tiling_const::L1_TWO_BUFFER +
           (params.isAFullLoad ? aL1OneBuffer : aL1OneBuffer * l1BufferNum);
}

uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::CalcAFullLoadL1Size(uint64_t baseM) const
{
    if (inputParams_.transA) {
        return baseM * GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_BLOCK),
                                           inputParams_.aDtype);
    }
    return baseM * ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype),
                                  qmmv3_tiling_const::CUBE_REDUCE_BLOCK);
}

// Use the padded L1 layout as a proxy for full-K data traffic.
uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::CalcAFullKLoadSize(uint64_t mSize) const
{
    const uint64_t aReduceAlign = GetShapeWithDataType(qmmv3_tiling_const::CUBE_REDUCE_BLOCK, inputParams_.aDtype);
    const uint64_t alignedM = ops::CeilAlign(mSize,
                                             inputParams_.transA ? aReduceAlign : qmmv3_tiling_const::CUBE_BLOCK);
    const uint64_t fullKa = ops::CeilAlign(inputParams_.kSize,
                                           inputParams_.transA ? qmmv3_tiling_const::CUBE_BLOCK : aReduceAlign);
    return GetSizeWithDataType(alignedM * fullKa, inputParams_.aDtype);
}

uint64_t AdaptiveSlidingWindowCubeBasicAPITiling::CalcBFullKLoadSize(uint64_t nSize) const
{
    const uint64_t bReduceAlign = GetShapeWithDataType(qmmv3_tiling_const::CUBE_REDUCE_BLOCK, inputParams_.bDtype);
    const uint64_t alignedN = ops::CeilAlign(nSize,
                                             inputParams_.transB ? qmmv3_tiling_const::CUBE_BLOCK : bReduceAlign);
    const uint64_t fullKb = ops::CeilAlign(inputParams_.kSize,
                                           inputParams_.transB ? bReduceAlign : qmmv3_tiling_const::CUBE_BLOCK);
    return GetSizeWithDataType(alignedN * fullKb, inputParams_.bDtype);
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::ShouldKeepAFullLoadByRepeatLoadRatio() const
{
    if (adaptiveWin_.nBlockCnt <= 1UL || adaptiveWin_.mBlockCnt == 0UL) {
        return false;
    }
    const double singleRoundABytes = static_cast<double>(CalcAFullKLoadSize(inputParams_.mSize));
    const double repeatABytes = singleRoundABytes * static_cast<double>(adaptiveWin_.nBlockCnt - 1UL);
    const double nonFullLoadABytes = singleRoundABytes * static_cast<double>(adaptiveWin_.nBlockCnt);
    double singleRoundBBytes = static_cast<double>(CalcBFullKLoadSize(inputParams_.nSize));
    if (inputParams_.isPerChannel) {
        singleRoundBBytes += static_cast<double>(GetSizeWithDataType(inputParams_.nSize, inputParams_.scaleDtype));
    }
    const double nonFullLoadBBytes = singleRoundBBytes * static_cast<double>(adaptiveWin_.mBlockCnt);
    const double totalLoadBytes = nonFullLoadABytes + nonFullLoadBBytes;
    return totalLoadBytes > 0.0 && repeatABytes / totalLoadBytes > REPEAT_A_LOAD_RATIO_THRESHOLD;
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::IsCubeMte2Bound(double gmBandwidthTbps, double l2BandwidthTbps) const
{
    const uint64_t usedCoreNum = CalUsedCoreNum();
    if (gmBandwidthTbps <= 0.0 || l2BandwidthTbps <= 0.0 || adaptiveWin_.baseM == 0UL || adaptiveWin_.baseN == 0UL ||
        usedCoreNum == 0UL) {
        return false;
    }
    const uint64_t aInnerAxis = inputParams_.transA ? inputParams_.mSize : inputParams_.kSize;
    const uint64_t bInnerAxis = inputParams_.transB ? inputParams_.kSize : inputParams_.nSize;
    const bool isInnerAxisAligned = GetSizeWithDataType(aInnerAxis, inputParams_.aDtype) %
                                            qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE ==
                                        0UL &&
                                    GetSizeWithDataType(bInnerAxis, inputParams_.bDtype) %
                                            qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE ==
                                        0UL;
    return !isInnerAxisAligned || EstimateCubeMte2TimeUs(gmBandwidthTbps, l2BandwidthTbps) > EstimateCubeTimeUs();
}

double AdaptiveSlidingWindowCubeBasicAPITiling::EstimateCubeMte2TimeUs(double gmBandwidthTbps,
                                                                       double l2BandwidthTbps) const
{
    const double singleRoundABytes = static_cast<double>(CalcAFullKLoadSize(inputParams_.mSize));
    double singleRoundBBytes = static_cast<double>(CalcBFullKLoadSize(inputParams_.nSize));
    if (inputParams_.isPerChannel) {
        singleRoundBBytes += static_cast<double>(GetSizeWithDataType(inputParams_.nSize, inputParams_.scaleDtype));
    }
    const double singleRoundBiasBytes = inputParams_.hasBias ? static_cast<double>(GetSizeWithDataType(
                                                                   inputParams_.nSize, inputParams_.biasDtype)) :
                                                               0.0;
    const uint64_t mBlockCnt = ops::CeilDiv(inputParams_.mSize, adaptiveWin_.baseM);
    const uint64_t nBlockCnt = ops::CeilDiv(inputParams_.nSize, adaptiveWin_.baseN);
    const uint64_t batchCount = std::max<uint64_t>(1UL, inputParams_.batchC);
    const uint64_t aLoadCount = batchCount * (isAFullLoad_ ? 1UL : nBlockCnt);
    const uint64_t bLoadCount = batchCount * mBlockCnt;
    const uint64_t biasLoadCount = inputParams_.hasBias ? batchCount * mBlockCnt : 0UL;
    const uint64_t aGmLoadCount = std::min<uint64_t>(aLoadCount, std::max<uint64_t>(1UL, inputParams_.batchA));
    const uint64_t bGmLoadCount = std::min<uint64_t>(bLoadCount, std::max<uint64_t>(1UL, inputParams_.batchB));
    const uint64_t biasGmLoadCount = std::min<uint64_t>(biasLoadCount, std::max<uint64_t>(1UL, inputParams_.batchBias));
    const double gmLoadBytes = singleRoundABytes * static_cast<double>(aGmLoadCount) +
                               singleRoundBBytes * static_cast<double>(bGmLoadCount) +
                               singleRoundBiasBytes * static_cast<double>(biasGmLoadCount);
    const double l2LoadBytes = singleRoundABytes * static_cast<double>(aLoadCount - aGmLoadCount) +
                               singleRoundBBytes * static_cast<double>(bLoadCount - bGmLoadCount) +
                               singleRoundBiasBytes * static_cast<double>(biasLoadCount - biasGmLoadCount);
    return gmLoadBytes / (gmBandwidthTbps * qmmv3_tiling_const::BYTES_PER_US_PER_TBPS) +
           l2LoadBytes / (l2BandwidthTbps * qmmv3_tiling_const::BYTES_PER_US_PER_TBPS);
}

double AdaptiveSlidingWindowCubeBasicAPITiling::EstimateCubeTimeUs() const
{
    const uint64_t alignedM = ops::CeilAlign(inputParams_.mSize, qmmv3_tiling_const::CUBE_BLOCK);
    const uint64_t alignedN = ops::CeilAlign(inputParams_.nSize, qmmv3_tiling_const::CUBE_BLOCK);
    const uint64_t alignedK = ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_REDUCE_BLOCK);
    const uint64_t batchCount = std::max<uint64_t>(1UL, inputParams_.batchC);
    const double totalCubeMacs = static_cast<double>(batchCount) * static_cast<double>(alignedM) *
                                 static_cast<double>(alignedN) * static_cast<double>(alignedK);
    const double cubeMacsPerCycle = static_cast<double>(
        GetShapeWithDataType(qmmv3_tiling_const::B8_CUBE_MACS_PER_CYCLE, inputParams_.aDtype));
    return totalCubeMacs / static_cast<double>(CalUsedCoreNum()) / cubeMacsPerCycle /
           qmmv3_tiling_const::ASCEND_950_CUBE_FREQ_MHZ;
}

bool AdaptiveSlidingWindowCubeBasicAPITiling::CanOpenMultiBufferByL1Estimate(bool isAFullLoad, uint64_t baseM,
                                                                             uint64_t baseN) const
{
    if (!isAFullLoad) {
        const bool isAInnerKAligned = inputParams_.transA ||
                                      GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype) %
                                              qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE ==
                                          0UL;
        const bool isBInnerKAligned = !inputParams_.transB ||
                                      GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype) %
                                              qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE ==
                                          0UL;
        const bool isEstimatedTwoBufferNotOverK = 4UL * adaptiveWin_.baseK * qmmv3_tiling_const::L1_TWO_BUFFER <
                                                  inputParams_.kSize;
        if (!isEstimatedTwoBufferNotOverK || !isAInnerKAligned || !isBInnerKAligned) {
            return false;
        }
    }
    const uint64_t estimatedKL1 = static_cast<uint64_t>(STEP_K_TWO) * adaptiveWin_.baseK;
    const CubeL1EstimateParams estimateParams = {estimatedKL1, baseM, baseN, isAFullLoad};
    return SelectL1BufferNum(estimateParams) != qmmv3_tiling_const::L1_TWO_BUFFER;
}

void AdaptiveSlidingWindowCubeBasicAPITiling::UpdateAFullLoadStatus()
{
    uint64_t realBaseMSize = adaptiveWin_.mBaseTailSplitCnt == 1UL ? adaptiveWin_.baseM : adaptiveWin_.mTailMain;
    uint64_t singleCoreASize = realBaseMSize *
                               (inputParams_.transA ?
                                    GetSizeWithDataType(
                                        ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_BLOCK),
                                        inputParams_.aDtype) :
                                    ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype),
                                                   qmmv3_tiling_const::CUBE_REDUCE_BLOCK));

    if (compileInfo_.npuArch != NpuArch::DAV_3510) {
        isAFullLoad_ = singleCoreASize <= aicoreParams_.l1Size / qmmv3_tiling_const::AFULLLOAD_SINGLE_CORE_A_SCALER &&
                       adaptiveWin_.mBlockCnt < qmmv3_tiling_const::WINDOW_LEN &&
                       aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0 &&
                       adaptiveWin_.totalBlockCnt > aicoreParams_.aicNum && inputParams_.batchC == 1;
        if (isAFullLoad_ && adaptiveWin_.baseM != realBaseMSize) {
            adaptiveWin_.baseM = realBaseMSize;
            adaptiveWin_.mBaseTailSplitCnt = 1UL;
            adaptiveWin_.mTailMain = 0UL;
        }
        return;
    }

    const bool isAFullLoadCandidate = singleCoreASize <=
                                          aicoreParams_.l1Size / qmmv3_tiling_const::AFULLLOAD_SINGLE_CORE_A_SCALER &&
                                      adaptiveWin_.mBlockCnt < qmmv3_tiling_const::WINDOW_LEN &&
                                      aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0 &&
                                      adaptiveWin_.totalBlockCnt > aicoreParams_.aicNum && inputParams_.batchC == 1;
    isAFullLoad_ = false;
    if (!isAFullLoadCandidate) {
        return;
    }
    if (CanOpenMultiBufferByL1Estimate(true, realBaseMSize, adaptiveWin_.baseN)) {
        isAFullLoad_ = true;
    } else if (CanOpenMultiBufferByL1Estimate(false, adaptiveWin_.baseM, adaptiveWin_.baseN) &&
               !ShouldKeepAFullLoadByRepeatLoadRatio()) {
        return;
    } else {
        isAFullLoad_ = true;
    }
    if (isAFullLoad_ && adaptiveWin_.baseM != realBaseMSize) {
        adaptiveWin_.baseM = realBaseMSize;
        adaptiveWin_.mBaseTailSplitCnt = 1UL;
        adaptiveWin_.mTailMain = 0UL;
    }
}

void AdaptiveSlidingWindowCubeBasicAPITiling::UpdateBFullLoadStatus()
{
    if (isAFullLoad_ || compileInfo_.npuArch != NpuArch::DAV_RESV) {
        isBFullLoad_ = false;
        return;
    }
    uint64_t realBaseNSize = adaptiveWin_.nBaseTailSplitCnt == 1UL ? adaptiveWin_.baseN : adaptiveWin_.nTailMain;
    uint64_t singleCoreBSize = realBaseNSize *
                               (inputParams_.transB ?
                                    ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype),
                                                   qmmv3_tiling_const::CUBE_REDUCE_BLOCK) :
                                    GetSizeWithDataType(
                                        ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_BLOCK),
                                        inputParams_.bDtype));

    isBFullLoad_ = singleCoreBSize <= aicoreParams_.l1Size / qmmv3_tiling_const::AFULLLOAD_SINGLE_CORE_B_SCALER &&
                   adaptiveWin_.nBlockCnt < qmmv3_tiling_const::WINDOW_LEN &&
                   aicoreParams_.aicNum % adaptiveWin_.nBlockCnt == 0 &&
                   adaptiveWin_.totalBlockCnt > aicoreParams_.aicNum && inputParams_.batchC == 1;
    if (isBFullLoad_ && adaptiveWin_.baseN != realBaseNSize) {
        adaptiveWin_.baseN = realBaseNSize;
        adaptiveWin_.nBaseTailSplitCnt = 1UL;
        adaptiveWin_.nTailMain = 0UL;
    }
}

void AdaptiveSlidingWindowCubeBasicAPITiling::AnalyseFullLoadInfo()
{
    isABFullLoad_ = false;
    isBFullLoad_ = false;
    UpdateAFullLoadStatus();
    UpdateBFullLoadStatus();
}

void AdaptiveSlidingWindowCubeBasicAPITiling::CalcTailRoundBasicBlockSplit()
{
    AdaptiveSlidingWindowTiling::CalcTailRoundBasicBlockSplit();
    if (compileInfo_.npuArch == NpuArch::DAV_3510) {
        NormalizeSingleRoundTailSplitBasicBlock();
    }
}

void AdaptiveSlidingWindowCubeBasicAPITiling::NormalizeSingleRoundTailSplitBasicBlock()
{
    if (adaptiveWin_.totalWinCnt != 1UL || adaptiveWin_.tailWinBlockCnt == 0UL ||
        (adaptiveWin_.mTailTile == 1UL && adaptiveWin_.nTailTile == 1UL)) {
        return;
    }

    const uint64_t baseMAlignSize = inputParams_.transA ?
                                        GetShapeWithDataType(qmmv3_tiling_const::L1_ALIGN_SIZE, inputParams_.aDtype) :
                                        qmmv3_tiling_const::CUBE_BLOCK;
    const uint64_t baseNAlignSize = GetBaseNAlignSize(qmmv3_tiling_const::L1_ALIGN_SIZE);
    const uint64_t newBaseM = GetSingleRoundTailSplitBase(inputParams_.mSize, adaptiveWin_.baseM,
                                                          adaptiveWin_.mTailTile, baseMAlignSize);
    const uint64_t newBaseN = GetSingleRoundTailSplitBase(inputParams_.nSize, adaptiveWin_.baseN,
                                                          adaptiveWin_.nTailTile, baseNAlignSize);
    if (newBaseM == 0UL || newBaseN == 0UL || newBaseM > adaptiveWin_.baseM || newBaseN > adaptiveWin_.baseN ||
        (newBaseM == adaptiveWin_.baseM && newBaseN == adaptiveWin_.baseN)) {
        return;
    }

    adaptiveWin_.baseM = newBaseM;
    adaptiveWin_.baseN = newBaseN;
    adaptiveWin_.mTailTile = 1UL;
    adaptiveWin_.nTailTile = 1UL;
    LoadBalanceDataReset();
    CalcBlockWindowInfo();
    OptimizeEdgeBasicBlock();
}

void AdaptiveSlidingWindowCubeBasicAPITiling::SetTilingData()
{
    useWithoutBatchTilingData_ = IsWithoutBatchTilingData();
    tilingDataSize_ = useWithoutBatchTilingData_ ?
                          sizeof(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData) :
                          sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);

    QuantBatchMatMulV3TilingUtil::SetCommonTilingData(inputParams_, tilingData_);
    tilingData_.matmulTiling.weightMustHitL2 = static_cast<uint8_t>(
        IsWeightMustHitL2(inputParams_, basicTiling_.baseM));
    if (inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        tilingData_.params.x1QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::DEFAULT);
        tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERCHANNEL_MODE);
        if (inputParams_.isDoubleScale) {
            tilingData_.params.x1QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERTENSOR_MODE);
            tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERTENSOR_MODE);
        } else if (inputParams_.isPerTensor) {
            tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERTENSOR_MODE);
        }
    } else if (inputParams_.isDoubleScale) {
        tilingData_.params.x1QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERTENSOR_MODE);
        tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERTENSOR_MODE);
    } else if (inputParams_.isPerTensor) {
        tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERTENSOR_MODE);
    } else if (inputParams_.isPerChannel) {
        tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERCHANNEL_MODE);
    }
    tilingData_.adaptiveSlidingWin.mTailTile = adaptiveWin_.mTailTile;
    tilingData_.adaptiveSlidingWin.nTailTile = adaptiveWin_.nTailTile;
    tilingData_.adaptiveSlidingWin.mBaseTailSplitCnt = static_cast<uint32_t>(adaptiveWin_.mBaseTailSplitCnt);
    tilingData_.adaptiveSlidingWin.nBaseTailSplitCnt = static_cast<uint32_t>(adaptiveWin_.nBaseTailSplitCnt);
    tilingData_.adaptiveSlidingWin.mTailMain = static_cast<uint32_t>(adaptiveWin_.mTailMain);
    tilingData_.adaptiveSlidingWin.nTailMain = static_cast<uint32_t>(adaptiveWin_.nTailMain);

    if (useWithoutBatchTilingData_) {
        SetWithoutBatchTilingData();
    }
}

void AdaptiveSlidingWindowCubeBasicAPITiling::SetWithoutBatchTilingData()
{
    withoutBatchTilingData_.m = static_cast<uint32_t>(inputParams_.mSize);
    withoutBatchTilingData_.n = static_cast<uint32_t>(inputParams_.nSize);
    withoutBatchTilingData_.k = static_cast<uint32_t>(inputParams_.kSize);
    withoutBatchTilingData_.kAL1 = tilingData_.matmulTiling.kAL1;
    withoutBatchTilingData_.kBL1 = tilingData_.matmulTiling.kBL1;
    withoutBatchTilingData_.baseM = static_cast<uint16_t>(basicTiling_.baseM);
    withoutBatchTilingData_.baseN = static_cast<uint16_t>(basicTiling_.baseN);
    withoutBatchTilingData_.baseK = static_cast<uint16_t>(basicTiling_.baseK);
    withoutBatchTilingData_.groupSizeM = static_cast<uint16_t>(inputParams_.groupSizeM);
    withoutBatchTilingData_.groupSizeN = static_cast<uint16_t>(inputParams_.groupSizeN);
    withoutBatchTilingData_.groupSizeK = static_cast<uint16_t>(inputParams_.groupSizeK);
    withoutBatchTilingData_.mTailTile = static_cast<uint16_t>(adaptiveWin_.mTailTile);
    withoutBatchTilingData_.nTailTile = static_cast<uint16_t>(adaptiveWin_.nTailTile);
    withoutBatchTilingData_.mBaseTailSplitCnt = static_cast<uint16_t>(adaptiveWin_.mBaseTailSplitCnt);
    withoutBatchTilingData_.nBaseTailSplitCnt = static_cast<uint16_t>(adaptiveWin_.nBaseTailSplitCnt);
    withoutBatchTilingData_.mTailMain = static_cast<uint16_t>(adaptiveWin_.mTailMain);
    withoutBatchTilingData_.nTailMain = static_cast<uint16_t>(adaptiveWin_.nTailMain);
    withoutBatchTilingData_.x1QuantMode = static_cast<uint8_t>(tilingData_.params.x1QuantMode);
    withoutBatchTilingData_.x2QuantMode = static_cast<uint8_t>(tilingData_.params.x2QuantMode);
    withoutBatchTilingData_.isBias = tilingData_.matmulTiling.isBias;
    withoutBatchTilingData_.biasDtype = static_cast<uint8_t>(inputParams_.biasDtype);
    withoutBatchTilingData_.nBufferNum = tilingData_.matmulTiling.nBufferNum;
    withoutBatchTilingData_.dbL0C = tilingData_.matmulTiling.dbL0C;
    withoutBatchTilingData_.weightMustHitL2 = tilingData_.matmulTiling.weightMustHitL2;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantBatchMatmulV3, AdaptiveSlidingWindowCubeBasicAPITiling, supportedNpuArch,
                                   TILING_PRIORITY);
} // namespace optiling

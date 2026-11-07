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
 * \file adaptive_sliding_window_cube_tiling.cpp
 * \brief
 */
#include <cstdlib>
#include <vector>

#include "common/op_host/op_tiling/tiling_type_mm.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_sliding_window_cube_tiling.h"
#include "base_block_calculator.h"
#include "l1_tiling_data_calculator.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"
#include "op_common/op_host/util/op_const_def.h"

namespace {

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(Ops::Base::DAV_3510),
                                               static_cast<int32_t>(NpuArch::DAV_RESV)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::CUBE_ASW;

// 调试用：AB/A/B 全载状态覆盖开关。未设置（或 -1）走原有判断逻辑，0 强制关闭，1 强制开启。
constexpr char ASW_AB_FULL_LOAD_OVERRIDE_ENV[] = "QBMMV3_ASW_AB_FULL_LOAD_OVERRIDE";
constexpr char ASW_A_FULL_LOAD_OVERRIDE_ENV[] = "QBMMV3_ASW_A_FULL_LOAD_OVERRIDE";
constexpr char ASW_B_FULL_LOAD_OVERRIDE_ENV[] = "QBMMV3_ASW_B_FULL_LOAD_OVERRIDE";

// 调试用：直接指定 L1 Tiling 的 depthA1/depthB1/stepKa/stepKb，未设置或非法时沿用计算值。
constexpr char ASW_DEPTH_A1_ENV[] = "QBMMV3_ASW_DEPTH_A1";
constexpr char ASW_DEPTH_B1_ENV[] = "QBMMV3_ASW_DEPTH_B1";
constexpr char ASW_STEP_KA_ENV[] = "QBMMV3_ASW_STEP_KA";
constexpr char ASW_STEP_KB_ENV[] = "QBMMV3_ASW_STEP_KB";

// 全载状态覆盖值：-1 表示未覆盖，0 表示强制关闭，1 表示强制开启。
int32_t GetEnvFullLoadOverride(const char* name)
{
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return -1;
    }
    char* endPtr = nullptr;
    long parsed = std::strtol(value, &endPtr, 10);
    if (endPtr == value || *endPtr != '\0' || (parsed != 0L && parsed != 1L)) {
        return -1;
    }
    return static_cast<int32_t>(parsed);
}

uint32_t GetEnvL1TilingOverride(const char* name, uint32_t defaultValue, const char* opName)
{
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return defaultValue;
    }
    char* endPtr = nullptr;
    unsigned long parsed = std::strtoul(value, &endPtr, 10);
    if (endPtr == value || *endPtr != '\0' || parsed == 0UL) {
        OP_LOGW(opName, "Invalid debug env %s=%s, keep default %u.", name, value, defaultValue);
        return defaultValue;
    }
    OP_LOGD(opName, "[Debug] Override %s by env: default %u -> %lu.", name, defaultValue, parsed);
    return static_cast<uint32_t>(parsed);
}
} // namespace

namespace optiling {

AdaptiveSlidingWindowCubeTiling::AdaptiveSlidingWindowCubeTiling(gert::TilingContext* context)
    : AdaptiveSlidingWindowTiling(context)
{
    AdaptiveSlidingWindowTiling::ResetTilingData();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
}

AdaptiveSlidingWindowCubeTiling::AdaptiveSlidingWindowCubeTiling(gert::TilingContext* context,
                                                                 DequantBmm::QuantBatchMatmulV3TilingDataParams* out)
    : AdaptiveSlidingWindowTiling(context, out)
{
    AdaptiveSlidingWindowTiling::ResetTilingData();
    InitCompileInfo();
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
}

bool AdaptiveSlidingWindowCubeTiling::IsCapable()
{
    bool isCubePerTensor = inputParams_.isPerTensor &&
                           ((inputParams_.aDtype == ge::DT_INT8 && inputParams_.biasDtype == ge::DT_INT32 &&
                             !inputParams_.isPertoken) ||
                            ((inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN ||
                              inputParams_.aDtype == ge::DT_FLOAT8_E5M2 || inputParams_.aDtype == ge::DT_HIFLOAT8) &&
                             (inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64)));
    bool isCubePerChannel = inputParams_.isPerChannel &&
                            (inputParams_.scaleDtype == ge::DT_UINT64 || inputParams_.scaleDtype == ge::DT_INT64 ||
                             inputParams_.cDtype == ge::DT_INT32);
    bool isFp8OrHif8TTBiasMix = IsFp8OrHif8TTFloatBiasMix(inputParams_);
    return compileInfo_.supportMmadS8S4 ||
           (!isFp8OrHif8TTBiasMix &&
            ((inputParams_.isDoubleScale && !inputParams_.isPerChannel) || isCubePerTensor || isCubePerChannel) &&
            inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ);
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
    basicTiling_.dbL0c = ((basicTiling_.baseM * basicTiling_.baseN * qmmv3_tiling_const::DATA_SIZE_L0C *
                               qmmv3_tiling_const::DOUBLE_BUFFER_NUM <=
                           aicoreParams_.l0cSize) &&
                          CheckBiasAndScale(basicTiling_.baseN, qmmv3_tiling_const::DOUBLE_BUFFER_NUM)) ?
                             qmmv3_tiling_const::DOUBLE_BUFFER_NUM :
                             1U;
    L1TilingMode mode = L1TilingMode::DEFAULT;
    if (compileInfo_.npuArch == NpuArch::DAV_RESV) {
        if (isABFullLoad_) {
            mode = L1TilingMode::PASS_OPTIMIZED_AB_FULL_LOAD;
        } else if (isAFullLoad_) {
            mode = L1TilingMode::PASS_OPTIMIZED_A_FULL_LOAD;
        } else if (isBFullLoad_) {
            mode = L1TilingMode::PASS_OPTIMIZED_B_FULL_LOAD;
        } else {
            mode = L1TilingMode::PASS_OPTIMIZED;
        }
    } else if (isAFullLoad_) {
        mode = L1TilingMode::A_L1_FULL_LOAD;
    }

    L1TilingDataCalculator l1Calculator(inputParams_, compileInfo_, basicTiling_.baseM, basicTiling_.baseN,
                                        basicTiling_.baseK);
    if (!l1Calculator.Compute(mode)) {
        return false;
    }
    const L1TilingData& l1TilingData = l1Calculator.GetOutput();
    basicTiling_.depthA1 = GetEnvL1TilingOverride(ASW_DEPTH_A1_ENV, static_cast<uint32_t>(l1TilingData.depthKa_),
                                                  inputParams_.opName);
    basicTiling_.depthB1 = GetEnvL1TilingOverride(ASW_DEPTH_B1_ENV, static_cast<uint32_t>(l1TilingData.depthKb_),
                                                  inputParams_.opName);
    basicTiling_.stepKa = GetEnvL1TilingOverride(ASW_STEP_KA_ENV, static_cast<uint32_t>(l1TilingData.stepKa_),
                                                 inputParams_.opName);
    basicTiling_.stepKb = GetEnvL1TilingOverride(ASW_STEP_KB_ENV, static_cast<uint32_t>(l1TilingData.stepKb_),
                                                 inputParams_.opName);
    return true;
}

void AdaptiveSlidingWindowCubeTiling::UpdateAFullLoadStatus()
{
    uint64_t realBaseMSize = compileInfo_.supportMmadS8S4 || adaptiveWin_.mBaseTailSplitCnt == 1UL ?
                                 adaptiveWin_.baseM :
                                 adaptiveWin_.mTailMain;
    const int32_t envOverride = GetEnvFullLoadOverride(ASW_A_FULL_LOAD_OVERRIDE_ENV);
    if (envOverride >= 0) {
        isAFullLoad_ = (envOverride != 0);
        OP_LOGD(inputParams_.opName, "[Debug] isAFullLoad_ forced to %d by %s.", isAFullLoad_ ? 1 : 0,
                ASW_A_FULL_LOAD_OVERRIDE_ENV);
    } else if (inputParams_.batchA != 1UL || IsMxKOdd() || IsMxBackwardTrans() || isTilingOut_ ||
               inputParams_.isPerBlock || inputParams_.cDtype == ge::DT_INT32) {
        isAFullLoad_ = false;
    } else {
        uint64_t singleCoreASizeWithFullLoad = realBaseMSize *
                                               (inputParams_.transA ?
                                                    GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize,
                                                                                       qmmv3_tiling_const::CUBE_BLOCK),
                                                                        inputParams_.aDtype) :
                                                    ops::CeilAlign(
                                                        GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype),
                                                        qmmv3_tiling_const::CUBE_REDUCE_BLOCK));
        // Empirical A full-load cap: keep A under 256KB so L1 still has room for B-side data and auxiliary buffers.
        constexpr uint64_t A_L1_LOAD_THRESHOLD = 256 * 1024UL;
        bool blockCntCmp = (adaptiveWin_.mBlockCnt <= adaptiveWin_.nBlockCnt);
        if (compileInfo_.supportMmadS8S4) {
            blockCntCmp = true;
        }
        isAFullLoad_ = singleCoreASizeWithFullLoad <= A_L1_LOAD_THRESHOLD && blockCntCmp &&
                       (((adaptiveWin_.mBlockCnt == 1UL || adaptiveWin_.mBlockCnt == 2UL ||
                          adaptiveWin_.mBlockCnt == 4UL) &&
                         aicoreParams_.aicNum >= adaptiveWin_.mBlockCnt &&
                         aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0) ||
                        adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum);
    }
    if (isAFullLoad_ && adaptiveWin_.baseM != realBaseMSize) {
        adaptiveWin_.baseM = realBaseMSize;
        adaptiveWin_.mBaseTailSplitCnt = 1UL;
        adaptiveWin_.mTailMain = 0UL;
    }
}

void AdaptiveSlidingWindowCubeTiling::UpdateBFullLoadStatus()
{
    const int32_t envOverride = GetEnvFullLoadOverride(ASW_B_FULL_LOAD_OVERRIDE_ENV);
    if (envOverride >= 0) {
        isBFullLoad_ = (envOverride != 0);
        OP_LOGD(inputParams_.opName, "[Debug] isBFullLoad_ forced to %d by %s.", isBFullLoad_ ? 1 : 0,
                ASW_B_FULL_LOAD_OVERRIDE_ENV);
        return;
    }
    if (!compileInfo_.supportMmadS8S4 || inputParams_.batchA != 1 || inputParams_.batchB != 1 ||
        inputParams_.aDtype != ge::DT_INT8 || inputParams_.bDtype != ge::DT_INT8 ||
        !(inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16) ||
        !(inputParams_.isPerTensor || inputParams_.isPerChannel) || isAFullLoad_ || isTilingOut_ ||
        inputParams_.cDtype == ge::DT_INT32) {
        isBFullLoad_ = false;
        return;
    }
    uint64_t singleCoreBSizeWithFullLoad = adaptiveWin_.baseN *
                                           (inputParams_.transB ?
                                                ops::CeilAlign(
                                                    GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype),
                                                    qmmv3_tiling_const::CUBE_REDUCE_BLOCK) :
                                                GetSizeWithDataType(
                                                    ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_BLOCK),
                                                    inputParams_.bDtype));

    isBFullLoad_ = singleCoreBSizeWithFullLoad <= aicoreParams_.l1Size / qmmv3_tiling_const::NUM_HALF &&
                   adaptiveWin_.mBlockCnt > adaptiveWin_.nBlockCnt &&
                   (((adaptiveWin_.nBlockCnt == 1UL || adaptiveWin_.nBlockCnt == 2UL ||
                      adaptiveWin_.nBlockCnt == 4UL) &&
                     aicoreParams_.aicNum >= adaptiveWin_.nBlockCnt &&
                     aicoreParams_.aicNum % adaptiveWin_.nBlockCnt == 0) ||
                    adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum);
}

void AdaptiveSlidingWindowCubeTiling::UpdateABFullLoadStatus()
{
    const int32_t envOverride = GetEnvFullLoadOverride(ASW_AB_FULL_LOAD_OVERRIDE_ENV);
    if (envOverride >= 0) {
        isABFullLoad_ = (envOverride != 0);
        OP_LOGD(inputParams_.opName, "[Debug] isABFullLoad_ forced to %d by %s.", isABFullLoad_ ? 1 : 0,
                ASW_AB_FULL_LOAD_OVERRIDE_ENV);
        return;
    }
    if (inputParams_.batchA != 1 || inputParams_.batchB != 1 || isTilingOut_ || inputParams_.isPerBlock ||
        !compileInfo_.supportMmadS8S4 || inputParams_.isPertoken || inputParams_.aDtype != ge::DT_INT8 ||
        !(inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_FLOAT16)) {
        isABFullLoad_ = false;
        return;
    }
    uint64_t singleCoreASizeWithFullLoad = adaptiveWin_.baseM *
                                           (inputParams_.transA ?
                                                GetSizeWithDataType(
                                                    ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_BLOCK),
                                                    inputParams_.aDtype) :
                                                ops::CeilAlign(
                                                    GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype),
                                                    qmmv3_tiling_const::CUBE_REDUCE_BLOCK));
    uint64_t singleCoreBSizeWithFullLoad = adaptiveWin_.baseN *
                                           (inputParams_.transB ?
                                                ops::CeilAlign(
                                                    GetSizeWithDataType(inputParams_.kSize, inputParams_.bDtype),
                                                    qmmv3_tiling_const::CUBE_REDUCE_BLOCK) :
                                                GetSizeWithDataType(
                                                    ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_BLOCK),
                                                    inputParams_.bDtype));

    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? adaptiveWin_.baseN * biasDtypeSize : 0UL;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? adaptiveWin_.baseN * scaleDtypeSize : 0UL;
    // AB full-load needs one operand small and combined A+B below this tuned cap to leave room for bias/scale.
    constexpr uint64_t AB_L1_SINGLE_LOAD_THRESHOLD = 64 * 1024UL;
    constexpr uint64_t AB_L1_BOTH_LOAD_THRESHOLD = 272 * 1024UL;
    bool hasEnoughL1 = aicoreParams_.l1Size >= singleCoreASizeWithFullLoad &&
                       aicoreParams_.l1Size - singleCoreASizeWithFullLoad >= singleCoreBSizeWithFullLoad &&
                       aicoreParams_.l1Size - singleCoreASizeWithFullLoad - singleCoreBSizeWithFullLoad >=
                           singleCoreBiasSize &&
                       aicoreParams_.l1Size - singleCoreASizeWithFullLoad - singleCoreBSizeWithFullLoad -
                               singleCoreBiasSize >=
                           singleCoreScaleSize;
    bool isABSizeInRange = AB_L1_BOTH_LOAD_THRESHOLD >= singleCoreASizeWithFullLoad &&
                           AB_L1_BOTH_LOAD_THRESHOLD - singleCoreASizeWithFullLoad >= singleCoreBSizeWithFullLoad;

    isABFullLoad_ = hasEnoughL1 && adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum &&
                    (singleCoreASizeWithFullLoad <= AB_L1_SINGLE_LOAD_THRESHOLD ||
                     singleCoreBSizeWithFullLoad <= AB_L1_SINGLE_LOAD_THRESHOLD) &&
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

REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantBatchMatmulV3, AdaptiveSlidingWindowCubeTiling, supportedNpuArch,
                                   TILING_PRIORITY);
} // namespace optiling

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
#include "quant_batch_matmul_v3_checker_for_mmads8s4.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_sliding_window_cube_tiling.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

namespace {
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t NUM_HALF = 2;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_RESV)};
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

bool AdaptiveSlidingWindowCubeTiling::CheckDtype() const
{
    auto* qmmV3Checker = new (std::nothrow) QuantBatchMatmulV3Checker4MmadS8S4(context_, inputParams_);
    OP_TILING_CHECK(
        qmmV3Checker == nullptr, CUBE_INNER_ERR_REPORT(inputParams_.opName, "Failed to instantiate qmmV3Checker"),
        return false);
    bool res = qmmV3Checker->CheckDtype();
    delete qmmV3Checker;
    OP_TILING_CHECK(!res, CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckDtype fail"), return false);
    return true;
}

bool AdaptiveSlidingWindowCubeTiling::CheckShape(
    const std::vector<gert::Shape*>& mandtoryShape, const gert::StorageShape* biasShape,
    const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const
{
    auto* qmmV3Checker = new (std::nothrow) QuantBatchMatmulV3Checker4MmadS8S4(context_, inputParams_);
    OP_TILING_CHECK(qmmV3Checker == nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Failed to instantiate qmmV3Checker"), return false);
    bool res = qmmV3Checker->CheckShape(mandtoryShape, biasShape, pertokenShape, dimValueOfMKN);
    delete qmmV3Checker;
    OP_TILING_CHECK(!res, CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckShape fail"), return false);
    return true;
}

void AdaptiveSlidingWindowCubeTiling::IsAFullLoad()
{
    if (inputParams_.batchA != 1UL || isTilingOut_ || inputParams_.cDtype == ge::DT_INT32) {
        isAFullLoad_ = false;
        return;
    }
    singleCoreASizeWithFullLoad_ =
        adaptiveWin_.baseM *
        (inputParams_.transA ?
             GetSizeWithDataType(ops::CeilAlign(inputParams_.kSize, CUBE_BLOCK), inputParams_.aDtype) :
             ops::CeilAlign(GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype), CUBE_REDUCE_BLOCK));
    constexpr uint64_t A_L1_LOAD_THRESHOLD = 256 * 1024UL;
    isAFullLoad_ =
        singleCoreASizeWithFullLoad_ <= A_L1_LOAD_THRESHOLD &&
        (((adaptiveWin_.mBlockCnt == 1UL || adaptiveWin_.mBlockCnt == 2UL || adaptiveWin_.mBlockCnt == 4UL) &&
          aicoreParams_.aicNum >= adaptiveWin_.mBlockCnt && aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0) ||
         adaptiveWin_.mBlockCnt * adaptiveWin_.nBlockCnt <= aicoreParams_.aicNum);
}

void AdaptiveSlidingWindowCubeTiling::IsBFullLoad()
{
    if (inputParams_.batchA != 1 || inputParams_.batchB != 1 || inputParams_.aDtype != ge::DT_INT8 ||
        inputParams_.bDtype != ge::DT_INT8 ||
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
        inputParams_.aDtype != ge::DT_INT8 ||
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

bool AdaptiveSlidingWindowCubeTiling::IsCalL1TilingDepth4MmadS8S4() const
{
    bool A8W8Flag = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT8;
    bool A8W4Flag = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT4;
    bool A4W4Flag = inputParams_.aDtype == ge::DT_INT4 && inputParams_.bDtype == ge::DT_INT4;
    bool quantModeSupport = inputParams_.isPerChannel || inputParams_.isPerTensor;
    return (A8W8Flag || A8W4Flag || A4W4Flag) && quantModeSupport;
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

REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantBatchMatmulV3, AdaptiveSlidingWindowCubeTiling, supportedNpuArch, strategy::CUBE_ASW);
} // namespace optiling

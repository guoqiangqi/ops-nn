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
 * \file weight_quant_batch_matmul_v2_row_split.h
 * \brief 小 shape 按行分核（RowSplit）kernel：仅沿 M 轴分核，N 轴整载，核号即起始块号，无滑窗/蛇形/尾窗重切
 */

#pragma once

#include "../weight_quant_batch_matmul_v2_constant.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#include "weight_quant_batch_matmul_v2_asw_custom_mmad.h"
#include "weight_quant_batch_matmul_v2_kernel_util.h"
#include "../tool.h"

#define RS_TEMPLATE_CLASS_PARAMS                                                                        \
    template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans, \
              QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType>
#define RS_TEMPLATE_FUNC_PARAMS \
    xType, wType, biasType, yType, aTrans, bTrans, antiQuantType, hasAntiQuantOffset, quantType

namespace WeightQuantBatchMatmulV2::Arch35 {

RS_TEMPLATE_CLASS_PARAMS
class WeightQuantBatchMatmulV2RowSplitKernel {
public:
    __aicore__ inline WeightQuantBatchMatmulV2RowSplitKernel() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
                                GM_ADDR quantScale, GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                const void* tilingData, TPipe* tPipe);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void SetMMParaAndCompute(uint64_t offsetA, uint64_t offsetB, uint64_t offsetC);

    uint32_t blockIdx_;
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2RowSplitTilingDataParams* tiling_;

    GlobalTensor<xType> aGlobal_;
    GlobalTensor<wType> bGlobal_;
    GlobalTensor<yType> cGlobal_;
    GlobalTensor<biasType> biasGlobal_;
    GlobalTensor<uint64_t> scaleGlobal_;
    uint64_t scaleScalar_ = 0;
    // 手写指令版 matmul（GM->L1->L0->Mmad->Fixpipe），接口与 matmul::MatmulImpl 一致
    WeightQuantBatchMatmulV2CustomMmad<RS_TEMPLATE_FUNC_PARAMS> mm_;
};

RS_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2RowSplitKernel<RS_TEMPLATE_FUNC_PARAMS>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale, GM_ADDR quantOffset,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, const void* tilingData, TPipe* tPipe)
{
    if ASCEND_IS_AIV {
        return;
    }
    tiling_ = static_cast<const wqbmmv2_tiling::WeightQuantBatchMatmulV2RowSplitTilingDataParams*>(tilingData);
    blockIdx_ = GetBlockIdx();
    if constexpr (antiQuantType == QuantType::PER_TENSOR) { // pertensor
        scaleScalar_ = *((__gm__ uint64_t*)antiquantScale);
    } else {
        scaleGlobal_.SetGlobalBuffer((__gm__ uint64_t*)antiquantScale);
    }
    aGlobal_.SetGlobalBuffer((__gm__ xType*)x);
    bGlobal_.SetGlobalBuffer((__gm__ wType*)weight);
    SetL2CacheHintHelper<xType, wType, biasType, yType>(tiling_->l2CacheDisable, aGlobal_, bGlobal_);
    cGlobal_.SetGlobalBuffer((__gm__ yType*)y);
    if (static_cast<bool>(tiling_->matmulTiling.isBias)) {
        biasGlobal_.SetGlobalBuffer((__gm__ biasType*)bias);
    }
    mm_.SetSubBlockIdx(0);
    mm_.Init(&tiling_->matmulTiling, tPipe);
}

RS_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2RowSplitKernel<RS_TEMPLATE_FUNC_PARAMS>::Process()
{
    if ASCEND_IS_AIV {
        return;
    }
    const uint64_t nSize = tiling_->matmulTiling.N;
    const uint64_t kSize = tiling_->matmulTiling.Ka;
    const uint64_t baseM = tiling_->matmulTiling.baseM;
    const uint64_t usedCoreNum = tiling_->matmulTiling.usedCoreNum;
    const uint64_t mBlockCnt = tiling_->mBlockCnt;
    const uint64_t mLastIndex = mBlockCnt - 1;
    // batch 轴全为 1，无 batch 偏移；按行分核：核号即起始块号，每轮步进 usedCoreNum，无除法/取模索引反推
    for (uint64_t roundIdx = 0; roundIdx < tiling_->round; ++roundIdx) {
        uint64_t mIndex = blockIdx_ + roundIdx * usedCoreNum;
        if (mIndex >= mBlockCnt) {
            break;
        }
        uint64_t singleCoreM = (mIndex == mLastIndex) ? tiling_->mTail : baseM;
        uint64_t mOffset = mIndex * baseM;
        mm_.SetSingleShape(singleCoreM, nSize, kSize);
        uint64_t offsetA = aTrans ? mOffset : mOffset * kSize;
        // N 轴整载：B/scale/bias 的偏移恒为 0
        uint64_t offsetC = mOffset * nSize;
        SetMMParaAndCompute(offsetA, 0, offsetC);
    }
}

RS_TEMPLATE_CLASS_PARAMS
__aicore__ inline void WeightQuantBatchMatmulV2RowSplitKernel<RS_TEMPLATE_FUNC_PARAMS>::SetMMParaAndCompute(
    uint64_t offsetA, uint64_t offsetB, uint64_t offsetC)
{
    if constexpr (antiQuantType == QuantType::PER_TENSOR) { // pertensor
        mm_.SetQuantScalar(scaleScalar_);
    } else {
        mm_.SetQuantVector(scaleGlobal_);
    }

    if (tiling_->matmulTiling.isBias) {
        mm_.SetBias(biasGlobal_);
    }
    mm_.SetFixShiftValue(static_cast<uint8_t>(tiling_->shiftValue));
    mm_.SetTensorA(aGlobal_[offsetA], aTrans);
    mm_.SetTensorB(bGlobal_[offsetB], bTrans);
    mm_.Iterate();
    mm_.GetTensorC(cGlobal_[offsetC]);
}
} // namespace WeightQuantBatchMatmulV2::Arch35

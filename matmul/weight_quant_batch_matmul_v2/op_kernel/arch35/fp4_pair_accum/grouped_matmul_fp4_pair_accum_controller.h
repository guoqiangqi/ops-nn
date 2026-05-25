/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_fp4_pair_accum_controller.h
 * \brief Initial standalone controller for FP4 E1M2 pair-accum matmul.
 */
#pragma once

#include "fp4_pair_accum_basic_block.h"

using AscendC::GetBlockIdx;

namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum {

template <typename xType, typename yType, typename biasType>
class GMMFp4PairAccumController {
public:
    __aicore__ inline GMMFp4PairAccumController() {}
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR bias, GM_ADDR y,
                                const Fp4PairAccumTiling* tiling, TPipe* pipe);
    __aicore__ inline void Process();

private:
    const Fp4PairAccumTiling* tiling_;
    uint64_t cubeBlockIdx_;
    Fp4PairAccumBasicBlock<xType, yType, biasType> basicBlock_;
};

template <typename xType, typename yType, typename biasType>
__aicore__ inline void GMMFp4PairAccumController<xType, yType, biasType>::Init(
    GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR bias, GM_ADDR y, const Fp4PairAccumTiling* tiling,
    TPipe* pipe)
{
    tiling_ = tiling;
    cubeBlockIdx_ = GetBlockIdx();
    if ASCEND_IS_AIV {
        cubeBlockIdx_ = cubeBlockIdx_ / AscendC::GetTaskRation();
    }
    basicBlock_.UpdateGlobalAddr(reinterpret_cast<__gm__ xType*>(a), reinterpret_cast<__gm__ xType*>(b),
                                 reinterpret_cast<__gm__ fp8_e8m0_t*>(scaleA),
                                 reinterpret_cast<__gm__ fp8_e8m0_t*>(scaleB),
                                 reinterpret_cast<__gm__ biasType*>(bias), reinterpret_cast<__gm__ yType*>(y));
    basicBlock_.Init(tiling, pipe);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void GMMFp4PairAccumController<xType, yType, biasType>::Process()
{
    uint64_t coreNum = tiling_->coreNum == 0 ? static_cast<uint64_t>(1) : tiling_->coreNum;
    uint64_t kL1Size = tiling_->kL1Size == 0 ? FP4_PAIR_ACCUM_DEFAULT_K_L1 : tiling_->kL1Size;
    uint64_t mBlockNum = CeilDiv(tiling_->mSize, FP4_PAIR_ACCUM_L1_M);
    uint64_t nBlockNum = CeilDiv(tiling_->nSize, FP4_PAIR_ACCUM_L1_N);
    uint64_t totalBlock = mBlockNum * nBlockNum;

    for (uint64_t block = cubeBlockIdx_; block < totalBlock; block += coreNum) {
        uint64_t mBlock = block / nBlockNum;
        uint64_t nBlock = block % nBlockNum;

        Fp4PairAccumOffsetParam param;
        param.mSize = tiling_->mSize;
        param.nSize = tiling_->nSize;
        param.kSize = tiling_->kSize;
        param.mOffset = mBlock * FP4_PAIR_ACCUM_L1_M;
        param.nOffset = nBlock * FP4_PAIR_ACCUM_L1_N;
        param.kOffset = 0;
        param.mL1Size = (param.mOffset + FP4_PAIR_ACCUM_L1_M) > param.mSize ?
                            param.mSize - param.mOffset :
                            FP4_PAIR_ACCUM_L1_M;
        param.nL1Size = (param.nOffset + FP4_PAIR_ACCUM_L1_N) > param.nSize ?
                            param.nSize - param.nOffset :
                            FP4_PAIR_ACCUM_L1_N;
        param.kL1Size = kL1Size;
        param.scaleKSize = CeilDiv(param.kSize, static_cast<uint64_t>(MX_GROUPSIZE));

        basicBlock_.ComputeBasicBlock(param);
    }

    basicBlock_.End();
}

} // namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum

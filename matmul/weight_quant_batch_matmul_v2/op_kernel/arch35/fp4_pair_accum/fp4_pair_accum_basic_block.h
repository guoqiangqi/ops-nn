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
 * \file fp4_pair_accum_basic_block.h
 * \brief Initial standalone FP4 E1M2 pair-accum basic block.
 */
#pragma once

#include "fp4_pair_accum_cube_compute.h"

namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum {

template <typename xType, typename yType, typename biasType>
class Fp4PairAccumBasicBlock {
public:
    __aicore__ inline Fp4PairAccumBasicBlock() {}
    __aicore__ inline void Init(const Fp4PairAccumTiling* tiling, TPipe* pipe)
    {
        if ASCEND_IS_AIC {
            cubeCompute_.Init(tiling, pipe);
        }
    }

    __aicore__ inline void UpdateGlobalAddr(__gm__ xType* a, __gm__ xType* b, __gm__ fp8_e8m0_t* scaleA,
                                            __gm__ fp8_e8m0_t* scaleB, __gm__ biasType* bias, __gm__ yType* y)
    {
        if ASCEND_IS_AIC {
            cubeCompute_.UpdateGlobalAddr(a, b, scaleA, scaleB, bias, y);
        }
    }

    __aicore__ inline void ComputeBasicBlock(const Fp4PairAccumOffsetParam& param)
    {
        if ASCEND_IS_AIV {
            return;
        }
        cubeCompute_.Compute(param);
    }

    __aicore__ inline void End()
    {
        if ASCEND_IS_AIC {
            cubeCompute_.End();
        }
    }

private:
    Fp4PairAccumCubeCompute<xType, yType, biasType> cubeCompute_;
};

} // namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum

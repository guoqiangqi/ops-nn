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
 * \file layer_norm_v4_regbase_common.h
 * \brief
 */

#ifndef LAYER_NORM_V4_REGBASE_COMMON_H
#define LAYER_NORM_V4_REGBASE_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../../inc/platform.h"

namespace LayerNormV4 {
using namespace AscendC;
using AscendC::Reg::StoreAlign;

constexpr static int64_t BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static uint32_t FLOAT_BYTES = 4;
constexpr static int64_t MAX_STRIDE = 65535;
constexpr static int64_t DOUBLE_BUFFER = 2;
constexpr static int64_t LOOP_HIGH_SHIFT = 21;
constexpr static int64_t LOOP_STRIDE_HIGH_SHIFT = 40;
constexpr static uint32_t NUM_TWO = 2;
constexpr static float POS_INF = 3.40282366920938E+38;
constexpr static float zero = 0.0f;
constexpr static uint32_t VL_B32 = GetVecLen() / sizeof(float);
constexpr static uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);

constexpr static AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// __simd_vf__ bodies of this directory's kernels.
// Internal section file: included here (after the shared constants above are defined)
// so every layer_norm_v4 kernel that includes this file compiles them.
#include "vf/layer_norm_v4_vf.h"

template <typename M>
__aicore__ inline void CastBatchMeanRstdToDtype(__ubuf__ float* batchMeanInAddr, __ubuf__ float* batchRstdInAddr,
                                                __ubuf__ M* batchMeanOutAddr, __ubuf__ M* batchRstdOutAddr,
                                                uint64_t currentANum)
{
    asc_vf_call<LayerNormV4CastBatchMeanRstdToDtypeVF<M>>(batchMeanInAddr, batchRstdInAddr, batchMeanOutAddr,
                                                          batchRstdOutAddr, currentANum);
}

} // namespace LayerNormV4

#endif // LAYER_NORM_V4_REGBASE_COMMON_H

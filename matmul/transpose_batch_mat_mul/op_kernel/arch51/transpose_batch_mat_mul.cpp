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
 * \file transpose_batch_mat_mul.cpp
 * \brief 5162 (arch51) TransposeBatchMatMul: Blaze TBMM path (fp16).
 */
#include "../../../mat_mul_v3/arch35/mat_mul_tiling_data.h"
#include "../arch35/transpose_batch_mat_mul_tiling_key.h"
#include "../arch35/transpose_batch_mat_mul_tiling_key_public.h"
#include "../arch35/transpose_batch_mat_mul_asw_kernel.h"

using namespace AscendC;

#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X1
#endif

template <int8_t PERM_X1, int8_t PERM_X2, int8_t BATCH_SPLIT, int8_t API_LEVEL, int8_t TBMODEL>
__global__ __aicore__ void transpose_batch_mat_mul(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR scalesGM,
                                                   GM_ADDR cGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    // 与 ASCENDC_TPL_ARGS_DECL 的 5 个字段对齐（缺 TBMODEL 会导致生成侧 per-key 入口对不上）。
    static_assert(TBMODEL == TRANSPOSE_BATCH_MAT_MUL_BASIC, "arch51 TBMM 仅支持 BASIC 模板");
    (void)BATCH_SPLIT;
    (void)API_LEVEL;
    AscendC::InitSocState();
    constexpr bool aTran = false;
    constexpr bool bTran = (PERM_X2 == 1);

    using layoutA = asc::te::nd_ext_layout_ptn;
    using layoutB = AscendC::Std::conditional_t<bTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using layoutC = asc::te::nd_ext_layout_ptn;

    REGISTER_TILING_DEFAULT(BatchMatMulV3TilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    TransposeBatchMatMulAdvanced::TBMMTensorKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                                   PERM_X1>(aGM, bGM, biasGM, scalesGM, cGM, nullptr, tilingData);
}

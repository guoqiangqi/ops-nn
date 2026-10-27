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
 * \file mat_mul_v3.cpp
 * \brief 5162 (arch51) MatMulV3: Blaze (Tensor-API) basic path only (fp16).
 */
#include "../arch35/mat_mul_tiling_key.h"
#include "../arch35/mat_mul_tiling_data.h"
#include "../arch35/mat_mul_pingpong_basic.h"

using namespace AscendC;

#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X1
#endif

#if defined(FORMAT_X2) && (FORMAT_X2 == FORMAT_FRACTAL_NZ)
constexpr bool IS_NZ_X2 = true;
#else
constexpr bool IS_NZ_X2 = false;
#endif

template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL>
__global__ __aicore__ void mat_mul_v3(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR cGM,
                                      GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    AscendC::InitSocState();
    constexpr bool aTran = (A_TRANS == 1);
    constexpr bool bTran = (B_TRANS == 1);

    using layoutA = AscendC::Std::conditional_t<aTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using layoutB = AscendC::Std::conditional_t<
        bTran, AscendC::Std::conditional_t<IS_NZ_X2, asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>,
        AscendC::Std::conditional_t<IS_NZ_X2, asc::te::nz_layout_ptn, asc::te::nd_ext_layout_ptn>>;
    using layoutC = asc::te::nd_ext_layout_ptn;

    REGISTER_TILING_DEFAULT(MatMulV3TilingDataCopy);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulBasicKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC>(
        aGM, bGM, biasGM, cGM, nullptr, tilingData);
}

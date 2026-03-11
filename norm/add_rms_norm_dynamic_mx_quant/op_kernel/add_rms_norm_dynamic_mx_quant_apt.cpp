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
 * \file add_rms_norm_dynamic_mx_quant_apt.cpp
 * \brief Kernel entry point with 12 TilingKey dispatch
 *
 * Full-load keys (1000-1005):
 *   1000 = FP4_E2M1 (quant_alg=0)
 *   1001 = FP4_E1M2 (quant_alg=0)
 *   1002 = FP8_E4M3FN (quant_alg=0)
 *   1003 = FP8_E5M2 (quant_alg=0)
 *   1004 = FP8_E4M3FN (quant_alg=1, ceil exponent)
 *   1005 = FP8_E5M2 (quant_alg=1, ceil exponent)
 *
 * Recompute keys (2000-2005): same type mapping as above
 */
#include "arch35/add_rms_norm_dynamic_mx_quant_regbase_full_load.h"
#include "arch35/add_rms_norm_dynamic_mx_quant_regbase_recompute.h"

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace AscendC;
using namespace AddRmsNormDynamicMxQuant;

extern "C" __global__ __aicore__ void add_rms_norm_dynamic_mx_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mxscale, GM_ADDR x, GM_ADDR rstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif

    // ===================== Full-load keys =====================
    if (TILING_KEY_IS(1000)) {
        // Full-load + FP4_E2M1, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp4x2_e2m1_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1001)) {
        // Full-load + FP4_E1M2, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp4x2_e1m2_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1002)) {
        // Full-load + FP8_E4M3FN, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp8_e4m3fn_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1003)) {
        // Full-load + FP8_E5M2, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp8_e5m2_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1004)) {
        // Full-load + FP8_E4M3FN, quant_alg=1 (ceil exponent)
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp8_e4m3fn_t, true> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1005)) {
        // Full-load + FP8_E5M2, quant_alg=1 (ceil exponent)
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp8_e5m2_t, true> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    }
    // ===================== Recompute keys =====================
    else if (TILING_KEY_IS(2000)) {
        // Recompute + FP4_E2M1, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp4x2_e2m1_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2001)) {
        // Recompute + FP4_E1M2, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp4x2_e1m2_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2002)) {
        // Recompute + FP8_E4M3FN, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp8_e4m3fn_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2003)) {
        // Recompute + FP8_E5M2, quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp8_e5m2_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2004)) {
        // Recompute + FP8_E4M3FN, quant_alg=1 (ceil exponent)
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp8_e4m3fn_t, true> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2005)) {
        // Recompute + FP8_E5M2, quant_alg=1 (ceil exponent)
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp8_e5m2_t, true> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, rstd, &tilingData);
        op.Process();
    }

#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
}

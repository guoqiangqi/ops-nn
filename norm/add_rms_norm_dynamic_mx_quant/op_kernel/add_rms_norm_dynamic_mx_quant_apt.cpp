/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file add_rms_norm_dynamic_mx_quant_apt.cpp
 * \brief Kernel entry for AddRmsNormDynamicMxQuant (R-full-load + FP8 MX quantization path)
 */

#include "arch35/add_rms_norm_dynamic_mx_quant_full_load_general.h"
#include "arch35/add_rms_norm_dynamic_mx_quant_full_load_general_fp4.h"
#include "arch35/add_rms_norm_dynamic_mx_quant_post.h"

using namespace AscendC;
using namespace AddRmsNormDynamicMxQuant;

extern "C" __global__ __aicore__ void add_rms_norm_dynamic_mx_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR x, GM_ADDR mxscale, GM_ADDR rstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }

    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

    // ================================================================
    // R全载模板 + FP8 MX量化通路
    // ================================================================
    // Tiling key encoding: inputKey * 1000 + outputKey * 100 + gammaKey * 10 + betaFlag
    //   inputKey : 1 = FP16, 2 = BF16  (compile-time, handled by DTYPE_X1)
    //   outputKey: 2 = E4M3FN, 3 = E5M2 (FP8 types, runtime via tilingData.dstType)
    //   gammaKey : 0 = same as x dtype, 1 = FP32 (runtime via tilingData in kernel)
    //   betaFlag : 0 = no beta, 1 = has beta (runtime via tilingData.betaFlag)
    //
    // FP8 E4M3FN output (outputKey=2): keys 1200~1211, 2200~2211
    // FP8 E5M2   output (outputKey=3): keys 1300~1311, 2300~2311

    // --- FP16 input + FP8_E4M3FN output ---
    if (TILING_KEY_IS(100)) {
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantTilingData, tilingDataIn, tiling);
        KernelAddRmsNormDynamicMxQuantFullLoadGeneral<DTYPE_X1, DTYPE_GAMMA, DTYPE_Y> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, x, mxscale, mxscale, rstd, &tilingDataIn);
        op.Process();
    } else if (TILING_KEY_IS(101)) {
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantTilingData, tilingDataIn, tiling);
        KernelAddRmsNormDynamicMxQuantFullLoadGeneral<DTYPE_X1, DTYPE_GAMMA, DTYPE_Y> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, x, mxscale, mxscale, rstd, &tilingDataIn);
        op.Process();
    // --- FP4 output (tiling key 十位=1) ---
    } else if (TILING_KEY_IS(110)) {
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormDynamicMxQuantTilingData, tilingDataIn, tiling);
        KernelAddRmsNormDynamicMxQuantFullLoadGeneralFP4<DTYPE_X1, DTYPE_GAMMA, DTYPE_Y> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, x, mxscale, mxscale, rstd, &tilingDataIn);
        op.Process();
    }

#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
}

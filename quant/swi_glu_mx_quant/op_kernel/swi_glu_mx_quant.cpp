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
 * \file swi_glu_mx_quant.cpp
 * \brief Kernel entry point for SwiGLU + MX quantization operator
 */

#include "swi_glu_mx_quant_regbase.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;
extern "C" __global__ __aicore__ void swi_glu_mx_quant(GM_ADDR x_gm, GM_ADDR y_gm, GM_ADDR scale_gm,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);

    // Get data type information from tiling
    // dstType: 0=FP4_E2M1, 1=FP4_E1M2, 2=FP8_E4M3FN, 3=FP8_E5M2
    int64_t dst_type = tiling_data.get_dstType();

    // For current implementation: only support FP8_E4M3FN (dst_type=2)
    // with FP16 input and FP32 computation
    if (TILING_KEY_IS(100)) {
        // activate_dim=-1, axis=-1 scenario
        if (dst_type == 2) {  // FP8_E4M3FN
            SwiGluMxQuant::SwiGluMxQuantRegbase<half, float, fp8_e4m3fn_t> op;
            op.Init(x_gm, y_gm, scale_gm, workspace, &tiling_data);
            op.Process();
        } else if (dst_type == 3) {  // FP8_E5M2
            SwiGluMxQuant::SwiGluMxQuantRegbase<half, float, fp8_e5m2_t> op;
            op.Init(x_gm, y_gm, scale_gm, workspace, &tiling_data);
            op.Process();
        } else {
            // FP4 types not yet implemented
            return;
        }
    }
}

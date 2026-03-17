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
 * \file swi_glu_mx_quant.cpp
 * \brief Kernel entry point for SwiGLU + MX quantization operator
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "arch35/swiglu_mx_quant_tiling_data.h"
#include "arch35/swiglu_mx_quant_common.h"
#include "arch35/swiglu_mx_quant_last_last.h"

using namespace AscendC;
extern "C" __global__ __aicore__ void swiglu_mx_quant(GM_ADDR x, GM_ADDR group_index,GM_ADDR y, GM_ADDR mxscale,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SwigluMxQuantTilingData);
    GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
    TPipe pipe;

    // Get data type information from tiling
    // For current implementation: only support FP8_E4M3FN (dst_type=2)
    // with FP16 input and FP32 computation
#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif
    if (TILING_KEY_IS(1000)) {
        // activate_dim=-1, axis=-1 group_index不存在
        SwigluMxQuant::SwigluMxQuantLastLast<DTYPE_X, DTYPE_Y, int32_t, false> op;
        op.Init(x, group_index, y, mxscale, usrWorkspace, &tilingData, &pipe);
        op.Process();
    }
    if (TILING_KEY_IS(1100)) {
        // activate_dim=-1, axis=-1 group_index存在且为int32
        SwigluMxQuant::SwigluMxQuantLastLast<DTYPE_X, DTYPE_Y, int32_t, true> op;
        op.Init(x, group_index,y, mxscale, usrWorkspace, &tilingData, &pipe);
        op.Process();
    }
    if (TILING_KEY_IS(1200)) {
        // activate_dim=-1, axis=-1 group_index存在且为int64
        SwigluMxQuant::SwigluMxQuantLastLast<DTYPE_X, DTYPE_Y, int64_t, true> op;
        op.Init(x, group_index,y, mxscale, usrWorkspace, &tilingData, &pipe);
        op.Process();
    }
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
}


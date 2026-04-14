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
 * \file rms_norm_grad_apt.cpp
 * \brief RmsNormGradDynamicMxQuantWithDualAxis Kernel File
 */
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "arch35/rms_norm_grad_regbase_dx_full_load.h"
#include "arch35/rms_norm_grad_regbase_dgamma.h"

extern "C" __global__ __aicore__ void rms_norm_grad_dynamic_mx_quant_with_dual_axis(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR gamma,
    GM_ADDR dgamma, GM_ADDR dx1, GM_ADDR mxscale1, GM_ADDR dx2, GM_ADDR mxscale2,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA_WITH_STRUCT(RmsNormGradDynamicMxQuantWithDualAxisRegbaseTilingData, tilingDataIn, tiling);
    AscendC::TPipe pipe;
    const RmsNormGradDynamicMxQuantWithDualAxisRegbaseTilingData* __restrict tilingDataDgamma = &tilingDataIn;
    const RmsNormGradDynamicMxQuantWithDualAxisRegbaseDxTilingData* __restrict tilingDataDx =
        &tilingDataIn.dxTilingData;
    if (TILING_KEY_IS(7000)) {
        RmsNormGrad::RegbaseDxFullLoad<DTYPE_DY, DTYPE_X, DTYPE_GAMMA, DTYPE_DGAMMA> opDX(&pipe, tilingDataDx);
        opDX.Init(dy, x, rstd, gamma, dgamma, dx1, mxscale1, dx2, mxscale2);
        opDX.Process();
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe.Reset();
        RmsNormGrad::RegbaseDgamma<DTYPE_DY, DTYPE_X, DTYPE_RSTD, 7000, 2> opDG(&pipe, tilingDataDgamma);
        opDG.Init(dy, x, rstd, gamma, dx1, dgamma);
        opDG.Process();
    } else if (TILING_KEY_IS(7001)) {
        RmsNormGrad::RegbaseDxFullLoad<DTYPE_DY, DTYPE_X, DTYPE_GAMMA, DTYPE_DGAMMA> opDX(&pipe, tilingDataDx);
        opDX.Init(dy, x, rstd, gamma, dgamma, dx1, mxscale1, dx2, mxscale2);
        opDX.Process();
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe.Reset();
        RmsNormGrad::RegbaseDgamma<DTYPE_DY, DTYPE_X, DTYPE_RSTD, 7001, 2> opDG(&pipe, tilingDataDgamma);
        opDG.Init(dy, x, rstd, gamma, dx1, dgamma);
        opDG.ProcessWithLargeRows();
    }
}

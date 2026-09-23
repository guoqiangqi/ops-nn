/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "afc_v47_5102_tensorutils.h"
#include "afc_v47_5102_cube.h"
#include "afc_v47_5102_vec.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 5102) && !defined(__DAV_M200__)
#error "AfcV47_5102 only supports MC62 / NpuArch 5102"
#endif

extern "C" __global__ __aicore__ void afc_v47_5102(GM_ADDR qwp, GM_ADDR xd8, GM_ADDR sT, GM_ADDR loT,
                                                    GM_ADDR xs, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    TILING_KEY_IS(0);
    KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_1);
    GET_TILING_DATA(tiling_data, tiling);
    PipeBarrier<PIPE_ALL>();
    int nch = tiling_data.nch;
    int ntile = tiling_data.ntile;
    int ngrp = tiling_data.ngrp;
    if constexpr (g_coreType == AscendC::MIX) {
        // dav-510r2 is a coupled core.  OPC emits one AiCore object, so the
        // split AIC/AIV branches used on v220 would both be compiled out.  Run
        // the same dataflow in three ordered phases through user workspace.
        afc_v47_5102_vec(qwp, xd8, sT, loT, xs, out, workspace, nch, ntile, ngrp, 0);
        PipeBarrier<PIPE_ALL>();
        afc_v47_5102_cube(qwp, xd8, sT, loT, xs, out, workspace, nch, ntile, ngrp);
        PipeBarrier<PIPE_ALL>();
        afc_v47_5102_vec(qwp, xd8, sT, loT, xs, out, workspace, nch, ntile, ngrp, 1);
    } else {
        if ASCEND_IS_AIC {
            afc_v47_5102_cube(qwp, xd8, sT, loT, xs, out, workspace, nch, ntile, ngrp);
        }
        if ASCEND_IS_AIV {
            afc_v47_5102_vec(qwp, xd8, sT, loT, xs, out, workspace, nch, ntile, ngrp);
        }
    }
}

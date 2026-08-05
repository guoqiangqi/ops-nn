/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file l2norm_gated.cpp
 * \brief l2norm_gated operator kernel entry (pure vector, AIV_ONLY).
 */
#include "l2norm_gated.h"
#include "l2norm_gated_tiling_data.h"

using namespace AscendC;
using namespace L2normGated;

extern "C" __global__ __aicore__ void l2norm_gated(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR z,
    GM_ADDR y, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(L2normGatedTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    (void)workspaceGM;  // This operator has no user workspace; all computation is done within UB

    // Declare supported tiling keys for opbuild precompiler discovery (two independent binaries).
    TILING_KEY_IS(0);   // DEFAULT: Branch B (Zone reuse, M>4096)
    TILING_KEY_IS(1);   // SMALL_M: Branch A (compile-time specialized, M<=4096)

    if (tilingData.dtype == 1) {
        GlobalTensor<half> xGm, wGm, bGm, zGm, yGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bias));
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
#if TILING_KEY_VAR == 1
        // Branch A: IS_SMALL_M=true, IS_RMS=true, HAS_Z=true, NORM_BEFORE_GATE=false, HAS_BIAS=false
        L2normGatedKernel<half, true, true, true, false, false> op;
#else
        // Branch B: IS_SMALL_M=false, runtime flags
        L2normGatedKernel<half, false> op;
#endif
        op.Init(xGm, wGm, bGm, zGm, yGm, &pipe, &tilingData);
        op.Process();
    } else {
        GlobalTensor<bfloat16_t> xGm, wGm, bGm, zGm, yGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(z));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
#if TILING_KEY_VAR == 1
        // Branch A: IS_SMALL_M=true, IS_RMS=true, HAS_Z=true, NORM_BEFORE_GATE=false, HAS_BIAS=false
        L2normGatedKernel<bfloat16_t, true, true, true, false, false> op;
#else
        // Branch B: IS_SMALL_M=false, runtime flags
        L2normGatedKernel<bfloat16_t, false> op;
#endif
        op.Init(xGm, wGm, bGm, zGm, yGm, &pipe, &tilingData);
        op.Process();
    }
}

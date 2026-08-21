/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_apply_add_sign.cpp
 * \brief inplace_apply_add_sign kernel entry
 */
#include "kernel_operator.h"
#include "inplace_apply_add_sign_tiling_data.h"
#include "inplace_apply_add_sign_kernel.h"

__global__ __aicore__ void inplace_apply_add_sign(
    GM_ADDR var, GM_ADDR m, GM_ADDR lr, GM_ADDR alpha,
    GM_ADDR sign_decay, GM_ADDR beta, GM_ADDR grad,
    GM_ADDR var_out, GM_ADDR m_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(InplaceApplyAddSignTilingData);
    GET_TILING_DATA_WITH_STRUCT(InplaceApplyAddSignTilingData, tilingData, tiling);

#if defined(DTYPE_VAR)
    using T = DTYPE_VAR;

    if (tilingData.scalarsValid == 0) {
        if constexpr (std::is_same_v<T, float>) {
            tilingData.lrFp32        = *reinterpret_cast<__gm__ float*>(lr);
            tilingData.alphaFp32     = *reinterpret_cast<__gm__ float*>(alpha);
            tilingData.signDecayFp32 = *reinterpret_cast<__gm__ float*>(sign_decay);
            tilingData.betaFp32      = *reinterpret_cast<__gm__ float*>(beta);
            tilingData.oneMinusBetaFp32 = 1.0f - tilingData.betaFp32;
        } else if constexpr (std::is_same_v<T, half>) {
            tilingData.lrFp32        = static_cast<float>(*reinterpret_cast<__gm__ half*>(lr));
            tilingData.alphaFp32     = static_cast<float>(*reinterpret_cast<__gm__ half*>(alpha));
            tilingData.signDecayFp32 = static_cast<float>(*reinterpret_cast<__gm__ half*>(sign_decay));
            tilingData.betaFp32      = static_cast<float>(*reinterpret_cast<__gm__ half*>(beta));
            tilingData.oneMinusBetaFp32 = 1.0f - tilingData.betaFp32;
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            auto bf16ToFloat = [](__gm__ uint16_t* addr) -> float {
                union { uint32_t u; float f; } conv;
                conv.u = static_cast<uint32_t>(*addr) << 16;
                return conv.f;
            };
            tilingData.lrFp32        = bf16ToFloat(reinterpret_cast<__gm__ uint16_t*>(lr));
            tilingData.alphaFp32     = bf16ToFloat(reinterpret_cast<__gm__ uint16_t*>(alpha));
            tilingData.signDecayFp32 = bf16ToFloat(reinterpret_cast<__gm__ uint16_t*>(sign_decay));
            tilingData.betaFp32      = bf16ToFloat(reinterpret_cast<__gm__ uint16_t*>(beta));
            tilingData.oneMinusBetaFp32 = 1.0f - tilingData.betaFp32;
        }
    }

    GM_ADDR ins[3]  = {var, m, grad};
    GM_ADDR outs[2] = {var_out, m_out};

    InplaceApplyAddSignKernel<T> kernel;
    kernel.Init(ins, outs, &tilingData);
    kernel.Process();
#endif
}

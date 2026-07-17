/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file multi_scale_deformable_attn_function_apt.cpp
 * \brief ascend950 kernel entry for MultiScaleDeformableAttnFunction
 *
 * Routing (channels = embedDims, dtype-agnostic):
 *   - channels >= 64 -> SIMD path, reuses 910b KernelMultiScaleDeformableAttn (TilingKey 0)
 *   - channels < 64  -> SIMT path (TilingKey 2)
 */

// generic.h is the original 910b non-template version (hardcoded DTYPE_VALUE).
// On 950, generic kernel only runs for fp32 (see if constexpr guard below).
// aclnn casts non-fp32 inputs with channels>=64 to fp32 before reaching the kernel,
// so DTYPE_VALUE is fp32 when the SIMD path is taken at runtime.
// For channels<64, aclnn does NOT cast; SIMT kernel handles fp16/bf16/fp32 natively.
#include <type_traits>
#include "ms_deform_attn_generic.h"
#include "arch35/ms_deform_attn_simt.h"

extern "C" __global__ __aicore__ void multi_scale_deformable_attn_function(GM_ADDR value, GM_ADDR valueSpatialShapes,
                                                                           GM_ADDR valueLevelStartIndex,
                                                                           GM_ADDR samplingLocations,
                                                                           GM_ADDR attentionWeights, GM_ADDR output,
                                                                           GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(2)) {
        // SIMT path: channels < 64 (any dtype)
        MsdaSimt::MsdaSimtKernel<DTYPE_VALUE> op(&tilingData);
        op.Init(value, valueSpatialShapes, valueLevelStartIndex, samplingLocations, attentionWeights, output);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        // Generic (SIMD) path: channels >= 64.
        // generic.h is non-template and hardcodes DTYPE_VALUE. On 950 bisheng backend,
        // Cast<int32, half> and Cast<int32, bfloat16_t> are NOT supported, so the generic
        // kernel only compiles for fp32. aclnn casts non-fp32+channels>=64 to fp32,
        // so DTYPE_VALUE is fp32 when this path is taken at runtime.
        // The if constexpr guards against compilation when DTYPE_VALUE is half/bfloat16_t
        // (channels<64 is routed to SIMT, never reaching here at runtime).
        if constexpr (std::is_same_v<DTYPE_VALUE, float>) {
            TPipe pipe;
            KernelMultiScaleDeformableAttn op;
            op.Init(value, valueSpatialShapes, valueLevelStartIndex, samplingLocations, attentionWeights, output,
                    &tilingData, &pipe);
            op.InitBuffer();
            op.GetLocalTensor();
            op.ClearOutput();
            op.Process();
            op.ReleaseEventID();
        }
    }
}

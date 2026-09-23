/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "fused_weight_quant_matmul_vc.h"
using FusedWeightQuantMatmul::TilingData;
extern "C" __global__ __aicore__ void fused_weight_quant_matmul(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquant_scale,
                                                                GM_ADDR antiquant_offset, GM_ADDR quant_scale,
                                                                GM_ADDR quant_offset, GM_ADDR bias, GM_ADDR y,
                                                                GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(TilingData);
#if defined(FWQM_ENABLE_950_TEST_CONFIG) && FWQM_ENABLE_950_TEST_CONFIG
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#endif
    AscendC::InitSocState();
    FusedWeightQuantMatmul::TilingData t;
    const __gm__ uint32_t* src = reinterpret_cast<__gm__ uint32_t*>(tiling);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&t);
    for (uint32_t i = 0; i < sizeof(t) / sizeof(uint32_t); i++)
        dst[i] = src[i];
    FusedWeightQuantMatmul::VcKernel kernel;
    kernel.Init(x, weight, antiquant_scale, antiquant_offset, quant_scale, bias, y, t);
    kernel.Process();
}

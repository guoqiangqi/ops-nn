/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_310.h
 * \brief
 */

#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "lib/matmul_intf.h"

#if defined(__DAV_C310__)
    #include "quant_batch_matmul_v4_constant.h"
    #include "quant_batch_matmul_v4_mx.h"
    #include "quant_batch_matmul_v4_perchannel.h"
    using namespace QuantBatchMatmulV4;
#endif

// if run with ttk without bias, can't get DTYPE_BIAS macro
#ifndef DTYPE_BIAS
    #define DTYPE_BIAS DTYPE_Y
#endif

#define INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(templateClass, ...)                                                          \
    do {                                                                                                             \
        GET_TILING_DATA_WITH_STRUCT(QuantBatchMatmulV4TilingData, tilingDataIn, tiling);                             \
        templateClass<DTYPE_X1, DTYPE_X2, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                                      \
        op.Init(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, userWS, &tilingDataIn, \
                tPipe);                                                                                              \
        op.Process();                                                                                                \
    } while (0)

#if defined(ORIG_DTYPE_X2) && defined(DT_FLOAT) && ORIG_DTYPE_X2 == DT_FLOAT
    #undef DTYPE_X2
    #define DTYPE_X2 fp4x2_e2m1_t
#endif

extern "C" __global__ __aicore__ void quant_batch_matmul_v4_310(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                                GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
                                                                GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR x2_table,
                                                                GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling,
                                                                AscendC::TPipe* tPipe)
{
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    #if defined(__DAV_C310__)
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
        if (TILING_KEY_IS(310UL)) {
            using inputXType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, false>;
            using inputWType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, true>;
            INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(QuantBatchMatmulV4PerChannelKernel, false, true, false,
                                            QuantType::PER_GROUP, bfloat16_t, inputXType, inputWType, false);
        } else if (TILING_KEY_IS(10300UL)) {
            using inputXType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, false>;
            using inputWType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, false>;
            INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(QuantBatchMatmulV4PerChannelKernel, false, false, false,
                                            QuantType::PER_GROUP, bfloat16_t, inputXType, inputWType, true);
        } else if (TILING_KEY_IS(410UL)) {
            using inputXType =
                MatmulTypeWithScale<TPosition::TSCM, TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, false, TPosition::GM>;
            using inputWType =
                MatmulTypeWithScale<TPosition::TSCM, TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, true, TPosition::GM>;
            INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(QuantBatchMatmulV4MxKernel, false, true, false, QuantType::MX,
                                            AscendC::fp8_e8m0_t, inputXType, inputWType, false);
        } else if (TILING_KEY_IS(10410UL)) {
            using inputXType =
                MatmulTypeWithScale<TPosition::TSCM, TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, false, TPosition::GM>;
            using inputWType =
                MatmulTypeWithScale<TPosition::TSCM, TPosition::TSCM, CubeFormat::NZ, DTYPE_X1, true, TPosition::GM>;
            INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(QuantBatchMatmulV4MxKernel, false, true, false, QuantType::MX,
                                            AscendC::fp8_e8m0_t, inputXType, inputWType, true);
        }
    #endif
}


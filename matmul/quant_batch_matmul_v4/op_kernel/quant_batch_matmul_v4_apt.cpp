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
 * \file quant_batch_matmul_v4_apt.cpp
 * \brief
 */

#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
// if run with ttk without bias, can't get DTYPE_BIAS macro
#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_Y
#endif

// "kernel_operator.h" should before defined(DT_FLOAT)
#if defined(ORIG_DTYPE_X2) && defined(DT_FLOAT) && ORIG_DTYPE_X2 == DT_FLOAT
#undef DTYPE_X2
#define DTYPE_X2 fp4x2_e2m1_t
#endif

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
// define DTYPE_X2 should before catlass
#include "arch35/catlass_convertor.h"
#include "arch35/quant_batch_matmul_v4_constant.h"
#include "arch35/quant_batch_matmul_v4_perchannel.h"
#else
#include "../quant_batch_matmul_v3/quant_batch_matmul_v3_base.h"
#include "../quant_batch_matmul_v3/arch35/qbmm_cube_on_the_fly.h"
#include "../quant_batch_matmul_v3/arch35/qbmm_cube_on_the_fly_al1_full_load.h"
#endif

using namespace QuantBatchMatmulV4;
using namespace AscendC;

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
namespace QuantBatchMatmulV4 {
namespace Arch35 {
template <class TemplateClass>
__aicore__ inline void InvokeWeightQuantBmmOpImpl(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                  GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
                                                  GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y, GM_ADDR workspace,
                                                  GM_ADDR tiling)
{
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    AscendC::TPipe tPipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(QuantBatchMatmulV4TilingData, tilingDataIn, tiling);
    TemplateClass op;
    op.Init(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, userWS, &tilingDataIn,
            &tPipe);
    op.Process();
}
}  // namespace Arch35
}  // namespace QuantBatchMatmulV4
#endif

extern "C" __global__ __aicore__ void quant_batch_matmul_v4(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                            GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
                                                            GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR x2_table,
                                                            GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
    if (TILING_KEY_IS(310UL)) {
        QuantBatchMatmulV4::Arch35::InvokeWeightQuantBmmOpImpl<QuantBatchMatmulV4PerChannelKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_BIAS, DTYPE_Y, false, true, false, QuantType::PER_GROUP, bfloat16_t, false>>(
            x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, workspace, tiling);
    } else if (TILING_KEY_IS(10300UL)) {
        QuantBatchMatmulV4::Arch35::InvokeWeightQuantBmmOpImpl<QuantBatchMatmulV4PerChannelKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_BIAS, DTYPE_Y, false, false, false, QuantType::PER_GROUP, bfloat16_t, true>>(
            x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, workspace, tiling);
    } else if (TILING_KEY_IS(410UL)) {
        QuantBatchMatmulV4::Arch35::Catlass::InvokeActKernel<410UL>(KERNEL_PARAMS);
    } else if (TILING_KEY_IS(10410UL)) {
        QuantBatchMatmulV4::Arch35::Catlass::InvokeActKernel<10410UL>(KERNEL_PARAMS);
    }
#else
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    AscendC::TPipe tPipe;
    // 复用DequantBmm::QuantBatchMatmulV3TilingDataParams
    REGISTER_TILING_DEFAULT(DequantBmm::QuantBatchMatmulV3TilingDataParams);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (TILING_KEY_IS(0)) {
        MatMulASWKernel<DTYPE_X1, DTYPE_X2, uint64_t, int32_t, DTYPE_Y, CubeFormat::ND, CubeFormat::NZ, CubeFormat::ND,
                        false, false, true, FusedOpType::NONE>
            op;
        op.Init(x1, x2, bias, x2_scale, x1_scale, x2_table, y, userWS, &tilingData, &tPipe);
        op.Process();
    } else if (TILING_KEY_IS(1000)) {
        QuantBatchMatmulV3::MatmulAswKernelAL1FullLoad<DTYPE_X1, DTYPE_X2, uint64_t, int32_t, DTYPE_Y, CubeFormat::ND,
                                                       CubeFormat::NZ, CubeFormat::ND, false, false, true,
                                                       FusedOpType::NONE>
            op;
        op.Init(x1, x2, bias, x2_scale, x1_scale, x2_table, y, userWS, &tilingData, &tPipe);
        op.Process();
    }
#endif
}

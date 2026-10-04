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
 * \file fused_mat_mul_sigmoid.cpp
 * \brief
 */

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../fused_mat_mul_sigmoid_tiling_data.h"
#include "../fused_mat_mul_sigmoid_tiling_key.h"
#include "fused_mat_mul_sigmoid_blaze.h"

using namespace AscendC;

#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X1
#endif

template <bool TRANS_A, bool TRANS_B>
__global__ __aicore__ void fused_mat_mul_sigmoid(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    AscendC::InitSocState();
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FusedMatMulSigmoid::FusedMatMulSigmoidTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedMatMulSigmoid::FusedMatMulSigmoidTilingData, tilingData, tiling);
    if (tilingData.m == 0 || tilingData.n == 0) {
        return;
    }
    FusedMatMulSigmoid::Arch35::FusedMatMulSigmoidBlazeKernel<DTYPE_X1, DTYPE_BIAS, TRANS_A, TRANS_B>(
        x1, x2, bias, y, workspace, tilingData);
}

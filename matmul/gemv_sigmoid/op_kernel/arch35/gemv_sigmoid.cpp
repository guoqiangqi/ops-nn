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
 * \file gemv_sigmoid.cpp
 * \brief
 */

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../gemv_sigmoid_tiling_data.h"
#include "../gemv_sigmoid_tiling_key.h"
#include "gemv_sigmoid_blaze.h"

using namespace AscendC;

template <int TEMPLATE_CUSTOM>
__global__ __aicore__ void gemv_sigmoid(GM_ADDR x, GM_ADDR weight, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(GemvSigmoid::GemvSigmoidTilingData);
    GET_TILING_DATA_WITH_STRUCT(GemvSigmoid::GemvSigmoidTilingData, tilingData, tiling);
    AscendC::InitSocState();
    (void)workspace;
    GemvSigmoid::Arch35::GemvSigmoidBlazeKernel<DTYPE_X, DTYPE_WEIGHT>(x, weight, out, tilingData);
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_reduce_grad.cpp
 * \brief InTrainingReduceGrad 算子 Kernel 入口（按 dy dtype 分发到 fp32 / fp16 路径）
 */

#include "kernel_operator.h"
#include "in_training_reduce_grad.h"

template <typename D_T_DY>
__global__ __aicore__ void in_training_reduce_grad(
    GM_ADDR dy, GM_ADDR x, GM_ADDR variance, GM_ADDR mean,
    GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR gamma, GM_ADDR pd_x,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    REGISTER_TILING_DEFAULT(InTrainingReduceGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(InTrainingReduceGradTilingData, tilingData, tiling);

    NsInTrainingReduceGrad::KernelInTrainingReduceGrad<D_T_DY> op;
    op.Init(dy, x, variance, mean, res_gamma, res_beta, gamma, pd_x, &tilingData);
    op.Process();
}

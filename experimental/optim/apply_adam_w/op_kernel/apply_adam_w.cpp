/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #include "apply_adam_w.h"

// 这里的 template <typename T> 必须保留，它用来接收框架传进来的具体类型
template <typename T>
__global__ __aicore__ void apply_adam_w(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR beta1, GM_ADDR beta2, 
    GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay, 
    GM_ADDR epsilon, GM_ADDR grad, GM_ADDR max_grad_norm, 
    GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out, 
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdamWTilingData, tilingData, tiling);
    MyApplyAdamW::KernelApplyAdamW<T> op; 
    op.Init(var, m, v, grad, max_grad_norm, var_out, m_out, v_out, 
            beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon, 
            tilingData.smallCoreDataNum, tilingData.bigCoreDataNum, tilingData.finalBigTileNum, 
            tilingData.finalSmallTileNum, tilingData.tileDataNum, tilingData.smallTailDataNum, 
            tilingData.bigTailDataNum, tilingData.tailBlockNum, tilingData.buffersign,
            tilingData.amsgrad, tilingData.maximize);

    op.Process();
}
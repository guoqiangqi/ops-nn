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
 * \file fused_adam.cpp
 * \brief
 */
#include "kernel_operator_list_tensor_intf.h"
#include "fused_adam_regbase.h"
#include "fused_adam_tiling_data.h"

using namespace AscendC;
using namespace FusedAdam;

// 顺序：amsgrad, gradScale, weightDecay, maximize
#define ADAM_BOOL_COMBOS \
    X(0,0,0,0) X(0,0,0,1) X(0,0,1,0) X(0,0,1,1) \
    X(0,1,0,0) X(0,1,0,1) X(0,1,1,0) X(0,1,1,1) \
    X(1,0,0,0) X(1,0,0,1) X(1,0,1,0) X(1,0,1,1) \
    X(1,1,0,0) X(1,1,0,1) X(1,1,1,0) X(1,1,1,1)

extern "C" __global__ __aicore__ void fused_adam(GM_ADDR params, GM_ADDR grads, GM_ADDR exp_avgs, GM_ADDR exp_avg_sqs, GM_ADDR max_exp_avg_sqs, GM_ADDR state_steps, GM_ADDR grad_scale, GM_ADDR found_inf, GM_ADDR params_ref, GM_ADDR exp_avgs_ref, GM_ADDR exp_avg_sqs_ref, GM_ADDR max_exp_avg_sqs_ref, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    REGISTER_TILING_DEFAULT(FusedAdamTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedAdamTilingData, tilingData, tiling);

    // 1. 从 tilingData 读取运行时的配置值（这是不可避免的运行时变量）
    uint8_t boolKey = (tilingData.amsgrad ? 8 : 0) |
                      (tilingData.gradScale ? 4 : 0) |
                      (tilingData.weightDecay ? 2 : 0) |
                      (tilingData.maximize ? 1 : 0);

    if (TILING_KEY_IS(0)) {
        switch (boolKey) {
            // 宏展开：自动生成 16 个 case，每个 case 对应一种 bool 组合
            #define X(a,b,c,d) \
                case ((a)<<3)|((b)<<2)|((c)<<1)|(d): { \
                    FusedAdamKernelRegbase<float, a, b, c, d> op(); \
                    op.Init(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, params_ref, grads_ref, exp_avgs_ref, exp_avg_sqs_ref, max_exp_avg_sqs_ref, tilingData, tensorStart, tensorEnd); \
                    op.Process(); \
                    break; \
                }
            ADAM_BOOL_COMBOS
            #undef X
            default: break;
        }
        // FusedAdamKernelRegbase<float> op(&pipe);
        // op.Init(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, params_ref,
        //         grads_ref, exp_avgs_ref, exp_avg_sqs_ref, max_exp_avg_sqs_ref, tilingData, tensorStart, tensorEnd);
        // op.Process();
    } else if (TILING_KEY_IS(1)) {
        switch (boolKey) {
            // 宏展开：自动生成 16 个 case，每个 case 对应一种 bool 组合
            #define X(a,b,c,d) \
                case ((a)<<3)|((b)<<2)|((c)<<1)|(d): { \
                    FusedAdamKernelRegbase<half, a, b, c, d> op(); \
                    op.Init(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, params_ref, grads_ref, exp_avgs_ref, exp_avg_sqs_ref, max_exp_avg_sqs_ref, tilingData, tensorStart, tensorEnd); \
                    op.Process(); \
                    break; \
                }
            ADAM_BOOL_COMBOS
            #undef X
            default: break;
        }
        // FusedAdamKernelRegbase<half> op(&pipe);
        // op.Init(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, params_ref,
        //         grads_ref, exp_avgs_ref, exp_avg_sqs_ref, max_exp_avg_sqs_ref, tilingData, tensorStart, tensorEnd);
        // op.Process();
    } else if (TILING_KEY_IS(2)) {
        switch (boolKey) {
            // 宏展开：自动生成 16 个 case，每个 case 对应一种 bool 组合
            #define X(a,b,c,d) \
                case ((a)<<3)|((b)<<2)|((c)<<1)|(d): { \
                    FusedAdamKernelRegbase<bfloat16_t, a, b, c, d> op(); \
                    op.Init(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, params_ref, grads_ref, exp_avgs_ref, exp_avg_sqs_ref, max_exp_avg_sqs_ref, tilingData, tensorStart, tensorEnd); \
                    op.Process(); \
                    break; \
                }
            ADAM_BOOL_COMBOS
            #undef X
            default: break;
        }
        // FusedAdamKernelRegbase<bfloat16_t> op(&pipe);
        // op.Init(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, params_ref,
        //         grads_ref, exp_avgs_ref, exp_avg_sqs_ref, max_exp_avg_sqs_ref, tilingData, tensorStart, tensorEnd);
        // op.Process();
    }
}

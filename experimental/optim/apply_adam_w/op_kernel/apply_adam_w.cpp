/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #include "apply_adam_w_float.h"
 #include "apply_adam_w_float16.h"
 #include "apply_adam_w_bfloat16.h"
 #include "apply_adam_w_tiling_data.h"
 
 using namespace AscendC;
 using namespace MyApplyAdamW;
 
 // Tiling key constants (对应我们在 Tiling 阶段设定的模式)
 #define FLOAT32_MODE 0
 #define FLOAT16_MODE 1
 #define BF16_MODE 2
 
 // 算子入口函数 (参数顺序严格对齐 TBE 原型以及前端算子信息库)
 extern "C" __global__ __aicore__ void apply_adam_w(
     GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR beta1_power, 
     GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR weight_decay, 
     GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad, 
     GM_ADDR max_grad_norm, GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
     GM_ADDR workspace, GM_ADDR tiling)
 {
     // 配置 Kernel 任务类型
     KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
     
     // 注册并获取 Tiling 数据
     REGISTER_TILING_DEFAULT(ApplyAdamWTilingData);
     GET_TILING_DATA_WITH_STRUCT(ApplyAdamWTilingData, tilingData, tiling);
 
     // 根据 Tiling Key 分发到不同精度的 Kernel 实现
     if (TILING_KEY_IS(FLOAT32_MODE)) {
         ApplyAdamWFp32Kernel op;
         op.Init(var, m, v, grad, max_grad_norm, 
                 var_out, m_out, v_out,
                 beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon,
                 tilingData.smallCoreDataNum, tilingData.bigCoreDataNum, tilingData.finalBigTileNum,
                 tilingData.finalSmallTileNum, tilingData.tileDataNum, tilingData.smallTailDataNum, 
                 tilingData.bigTailDataNum, tilingData.tailBlockNum, tilingData.buffersign, 
                 tilingData.amsgrad, tilingData.maximize);
         op.Process();
     } else if (TILING_KEY_IS(FLOAT16_MODE)) {
         ApplyAdamWFp16Kernel op;
         op.Init(var, m, v, grad, max_grad_norm, 
                 var_out, m_out, v_out,
                 beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon,
                 tilingData.smallCoreDataNum, tilingData.bigCoreDataNum, tilingData.finalBigTileNum,
                 tilingData.finalSmallTileNum, tilingData.tileDataNum, tilingData.smallTailDataNum, 
                 tilingData.bigTailDataNum, tilingData.tailBlockNum, tilingData.buffersign, 
                 tilingData.amsgrad, tilingData.maximize);
         op.Process();
     } else if (TILING_KEY_IS(BF16_MODE)) {
         ApplyAdamWBf16Kernel op;
         op.Init(var, m, v, grad, max_grad_norm, 
                 var_out, m_out, v_out,
                 beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon,
                 tilingData.smallCoreDataNum, tilingData.bigCoreDataNum, tilingData.finalBigTileNum,
                 tilingData.finalSmallTileNum, tilingData.tileDataNum, tilingData.smallTailDataNum, 
                 tilingData.bigTailDataNum, tilingData.tailBlockNum, tilingData.buffersign, 
                 tilingData.amsgrad, tilingData.maximize);
         op.Process();
     }
 }
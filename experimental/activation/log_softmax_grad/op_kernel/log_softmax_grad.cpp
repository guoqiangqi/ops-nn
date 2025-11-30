/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad.cpp
 * \brief AscendC kernel entry for LogSoftmaxGrad (Template Tiling / high_performance)
 */

#include "log_softmax_grad.h"             // NsLogSoftmaxGrad::LogSoftmaxGrad<T>
#include "log_softmax_grad_tiling_data.h"
#include "log_softmax_grad_tiling_key.h"  // LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16/FP32/BF16

// schMode 的取值和 log_softmax_grad_tiling_key.h 里保持一致

enum class LogSoftmaxGradTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FP16 = 0,
    TILING_KEY_EXAMPLE_FP32 = 1,
    TILING_KEY_EXAMPLE_BF16 = 2,
    
};



template <uint32_t schMode>
__global__ __aicore__ void log_softmax_grad(GM_ADDR y,         // input0: 前向 log_softmax 输出 (x/y)
                                            GM_ADDR gy,        // input1: 上游梯度 grad
                                            GM_ADDR gx,        // output0: 对前向输入的梯度
                                            GM_ADDR workspace,
                                            GM_ADDR tiling)
{
    // 标准写法：注册 TilingData 类型，并从 GM 的 tiling 缓冲中反序列化
    REGISTER_TILING_DEFAULT(LogSoftmaxGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogSoftmaxGradTilingData, td, tiling);

    // 对应 mix vector core 类型
    // KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);

    // 根据模板参数 schMode 选择不同 dtype 的算子实例
    if constexpr (schMode == static_cast<uint32_t>(LogSoftmaxGradTilingKey::TILING_KEY_EXAMPLE_FP16)) {
        NsLogSoftmaxGrad::LogSoftmaxGrad<half> op;
        // 正确顺序：y_forward, grad, grad_input
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LogSoftmaxGradTilingKey::TILING_KEY_EXAMPLE_FP32)) {
        NsLogSoftmaxGrad::LogSoftmaxGrad<float> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    } 
    if constexpr (schMode == static_cast<uint32_t>(LogSoftmaxGradTilingKey::TILING_KEY_EXAMPLE_BF16)) {
        NsLogSoftmaxGrad::LogSoftmaxGrad<bfloat16_t> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    }
}

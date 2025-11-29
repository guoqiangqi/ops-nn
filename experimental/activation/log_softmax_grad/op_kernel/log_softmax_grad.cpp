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

#include "tiling/tiling_api.h"
#include "log_softmax_grad.h"           // NsLogSoftmaxGrad::LogSoftmaxGrad<T>
#include "log_softmax_grad_tiling_data.h"
#include "log_softmax_grad_tiling_key.h" // LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16/FP32/BF16

using namespace NsLogSoftmaxGrad;

// schMode 的取值和 log_softmax_grad_tiling_key.h 里保持一致
// 日志里可以看到 Encode Book:
// [Template Tiling] Encode Book is {'schMode': {'00': 0, '01': 1, '10': 2}}
// 我们直接用那几个宏来做比较即可。
template <uint32_t schMode>
__global__ __aicore__ void log_softmax_grad(GM_ADDR y,
                                            GM_ADDR gy,
                                            GM_ADDR gx,
                                            GM_ADDR workspace,
                                            GM_ADDR tiling)
{
    // 标准写法：注册 TilingData 类型，并从 GM 的 tiling 缓冲中反序列化
    REGISTER_TILING_DEFAULT(LogSoftmaxGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogSoftmaxGradTilingData, td, tiling);

    // 对应 mix vector core 类型（和你之前一致）
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);

    // 根据模板参数 schMode 选择不同 dtype 的算子实例
    if constexpr (schMode == LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16) {
        LogSoftmaxGrad<half> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    } else if constexpr (schMode == LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP32) {
        LogSoftmaxGrad<float> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    } else if constexpr (schMode == LOG_SOFTMAX_GRAD_TPL_SCH_MODE_BF16) {
        LogSoftmaxGrad<bfloat16_t> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    } else {
        // 理论上不会走到这里，兜底给一个 fp32 分支
        LogSoftmaxGrad<float> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    }
}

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
 * \file sigmoid_cross_entropy_with_logits_apt.cpp
 * \brief Kernel entry point for SigmoidCrossEntropyWithLogits
 */

#include "kernel_operator.h"
#include "sigmoid_cross_entropy_with_logits_tilingdata.h"
#include "sigmoid_cross_entropy_with_logits_regbase.h"

using namespace AscendC;
template <uint64_t schId>
__global__ __aicore__ void sigmoid_cross_entropy_with_logits(GM_ADDR predict, GM_ADDR target, 
                                                                        GM_ADDR loss, GM_ADDR workspace, 
                                                                        GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    REGISTER_TILING_DEFAULT(SigmoidCrossEntropyWithLogitsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidCrossEntropyWithLogitsTilingData, tilingData, tiling);
    
    TPipe pipe;
    SigmoidCrossEntropyWithLogits::SigmoidCrossEntropyWithLogitsKernel<DTYPE_PREDICT> op;
    op.Init(predict, target, loss, workspace, &tilingData, &pipe);
    op.Process();
}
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
 * \file softmax_focal_loss_grad.cpp
 * \brief softmax_focal_loss_grad kernel entry
 */
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "arch35/softmax_focal_loss_grad_nd_vec.h"
#include "arch35/softmax_focal_loss_grad_tiling_data.h"
#include "arch35/softmax_focal_loss_grad_tiling_key.h"

using namespace AscendC;

// weight 是 OPTIONAL 输入: 它在本次调用里不存在时, CANN 生成的 wrapper 按"实际存在的输入"逐个产宏
// (opp/.../dynamic/softmax_focal_loss_grad.py 的 `if x is None: continue`), DTYPE_WEIGHT 不会生成,
// JIT 通路编到模板实参处即 use of undeclared identifier。兜底取 DTYPE_PRED: def 与 binary.json 声明的
// 两组组合均按序对齐(f16,f16)/(f32,f32), weight 恒与 pred 同 dtype(host tiling 已收成硬校验);
// 且 weight 缺省时 hasWeight==0, 该类型不参与任何访存, 仅作模板占位。
#ifndef DTYPE_WEIGHT
#define DTYPE_WEIGHT DTYPE_PRED
#endif

template <uint64_t hasWeight>
__global__ __aicore__ void softmax_focal_loss_grad(GM_ADDR pred, GM_ADDR target, GM_ADDR dout, GM_ADDR weight,
                                                   GM_ADDR grad, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxFocalLossGradArch35TilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxFocalLossGradArch35TilingData, tilingData, tiling);

    TPipe pipe;
    SoftmaxFocalLossGrad::SoftmaxFocalLossGradND<DTYPE_PRED, DTYPE_WEIGHT, hasWeight> op;
    op.Init(pred, target, dout, weight, grad, &tilingData, &pipe);
    op.Process();
}

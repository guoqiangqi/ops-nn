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
 * \file apply_proximal_gradient_descent.cpp
 * \brief ApplyProximalGradientDescent Kernel 入口
 *
 * dtype 由 def 驱动：DTYPE_VAR=var dtype（T），在入口处实例化 op 类的 T 模板实参。
 * 模板参数 BUFFER_MODE: 缓冲模式（0=单缓冲, 1=双缓冲）
 */

#include "apply_proximal_gradient_descent.h"

#ifdef __CCE_KT_TEST__
extern "C" __global__ __aicore__ void apply_proximal_gradient_descent(GM_ADDR var, GM_ADDR alpha, GM_ADDR l1,
                                                                      GM_ADDR l2, GM_ADDR delta, GM_ADDR varOut,
                                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ApplyProximalGradientDescentTilingData, tilingData, tiling);
    NsApplyProximalGradientDescent::ApplyProximalGradientDescent<DTYPE_VAR, 0> op;
    op.Init(var, alpha, l1, l2, delta, varOut, &tilingData);
    op.Process();
}
#else
template <int BUFFER_MODE>
__global__ __aicore__ void apply_proximal_gradient_descent(GM_ADDR var, GM_ADDR alpha, GM_ADDR l1, GM_ADDR l2,
                                                           GM_ADDR delta, GM_ADDR varOut, GM_ADDR workspace,
                                                           GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyProximalGradientDescentTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyProximalGradientDescentTilingData, tilingData, tiling);
    NsApplyProximalGradientDescent::ApplyProximalGradientDescent<DTYPE_VAR, BUFFER_MODE> op;
    op.Init(var, alpha, l1, l2, delta, varOut, &tilingData);
    op.Process();
}
#endif

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file poisson_nll_loss.cpp
 * \brief PoissonNllLoss kernel entry (hand-written, reduction=none stage-1).
 */

#include "arch35/poisson_nll_loss.h"

// workspace 入参是整块基址: 前 RESERVED_WORKSPACE(2201/3510 下 16MB)是框架系统区(dump/KFC 等),
// 用户临时数据必须从 GetUserWorkspace(workspace) 起写。tiling 申报的就是"系统区 + 用户区"
// (op_host/arch35/..._tiling_arch35.cpp 的 workspace 计算), 而内核此前直接以原始 workspace 为基址
// 绑定跨核 partial 缓冲(arch35/poisson_nll_loss.h:138 设址、:338 写、:353 读) ⇒ 用户数据落进系统保留区,
// 预留的 16MB 反而闲置; 一旦开 ASCENDC_DUMP/printf 或引入 lib-API 即互踩。
// 注: ASCENDC_CPU_DEBUG 下 GetUserWorkspace 恒等返回, 所以 kernel UT 全绿不构成"原写法没问题"的反证。
#ifdef __CCE_KT_TEST__
extern "C" __global__ __aicore__ void poisson_nll_loss(GM_ADDR input_x, GM_ADDR target, GM_ADDR loss, GM_ADDR workspace,
                                                       GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(PoissonNllLossTilingData, tilingData, tiling);
    NsPoissonNllLoss::KernelPoissonNllLoss<DTYPE_INPUT_X, float, 0> op;
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
    op.Init(input_x, target, loss, usrWorkspace, &tilingData);
    op.Process();
}
#else
template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void poisson_nll_loss(GM_ADDR input_x, GM_ADDR target, GM_ADDR loss, GM_ADDR workspace,
                                            GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PoissonNllLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(PoissonNllLossTilingData, tilingData, tiling);
    NsPoissonNllLoss::KernelPoissonNllLoss<D_T_X, float, BUFFER_MODE> op;
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
    op.Init(input_x, target, loss, usrWorkspace, &tilingData);
    op.Process();
}
#endif

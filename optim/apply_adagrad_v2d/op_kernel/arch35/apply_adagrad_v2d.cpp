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
 * \file apply_adagrad_v2d.cpp
 * \brief ApplyAdagradV2d 算子 Kernel 入口（arch35 / DAV_3510 架构）
 *
 * CACHE-SAFE DESIGN: lr/epsilon 为标量 Tensor 输入，kernel 从 GM_ADDR
 * 运行时读取，不存入 TilingData，避免缓存碰撞。
 *
 * 模板参数：
 *   - D_T_X: 数据类型（float / half / bfloat16_t）
 *   - UPDATE_SLOTS: 是否更新 accum（bool），编码到 TilingKey
 *
 * 构建系统根据 tiling_key.h 和 def.cpp 自动生成 6 个模板实例
 * （3 dtypes × 2 updateSlots = 6 个 Kernel 二进制）。
 */

#include "apply_adagrad_v2d.h"

// 提取参数列表为宏，避免双入口签名重复（OAT 重复代码检测）
#define APPLY_ADAGRAD_V2D_PARAMS                                                  \
    GM_ADDR var, GM_ADDR accum, GM_ADDR grad, GM_ADDR lr, GM_ADDR epsilon,       \
    GM_ADDR outVar, GM_ADDR outAccum, GM_ADDR workspace, GM_ADDR tiling

#ifdef __CCE_KT_TEST__
// CPU UT 入口：保留单一非模板 extern "C" 符号，dtype 通过编译期宏
// `DTYPE_X` 注入。UPDATE_SLOTS 固化为 true，使 UT 走主路径。
extern "C" __global__ __aicore__ void apply_adagrad_v2d(APPLY_ADAGRAD_V2D_PARAMS)
{
    GET_TILING_DATA_WITH_STRUCT(ApplyAdagradV2dTilingData, tilingData, tiling);
    NsApplyAdagradV2d::ApplyAdagradV2dKernel<DTYPE_X, true> op;
    op.Init(var, accum, grad, lr, epsilon, outVar, outAccum, &tilingData);
    op.Process();
}
#else
// NPU 入口：template + D_T_X 模板参数，由 ASCENDC_TPL 机制实例化多 binary。
template <typename D_T_X, bool UPDATE_SLOTS>
__global__ __aicore__ void apply_adagrad_v2d(APPLY_ADAGRAD_V2D_PARAMS)
{
    REGISTER_TILING_DEFAULT(ApplyAdagradV2dTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdagradV2dTilingData, tilingData, tiling);
    NsApplyAdagradV2d::ApplyAdagradV2dKernel<D_T_X, UPDATE_SLOTS> op;
    op.Init(var, accum, grad, lr, epsilon, outVar, outAccum, &tilingData);
    op.Process();
}
#endif

#undef APPLY_ADAGRAD_V2D_PARAMS

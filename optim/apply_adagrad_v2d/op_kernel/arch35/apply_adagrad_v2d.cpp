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
 * \brief ApplyAdagradV2D 算子 Kernel 入口（arch35 / DAV_3510 架构）
 *
 * 迭代三：FP32 直算分支 + FP16 升精度分支 + BF16 升精度分支。
 * 迭代三修复：添加 UPDATE_SLOTS bool 模板参数（防框架 TilingData 缓存复用）。
 * lr 缓存碰撞修复：添加 LR_ZERO bool 模板参数（将 lr==0 编码到 TilingKey，
 *   使框架为 lr==0 和 lr!=0 维护独立缓存）。
 *
 * 模板参数：
 *   - D_T_X: 数据类型（float / half / bfloat16_t），由 ASCENDC_TPL_DATATYPE_DECL 定义
 *   - UPDATE_SLOTS: 是否更新 accum（bool），由 ASCENDC_TPL_BOOL_DECL 定义
 *   - LR_ZERO: 学习率是否为零（bool），由 ASCENDC_TPL_BOOL_DECL 定义
 *
 * 构建系统根据 tiling_key.h 和 def.cpp 自动生成 12 个模板实例
 * （3 dtypes × 2 updateSlots × 2 lrZero = 12 个 Kernel 二进制）。
 *
 * 修复（issue_20260618）：UPDATE_SLOTS 模板参数现在传递给 Kernel 类，
 * 使 updateSlots 行为由编译期常量决定（if constexpr），不再从 TilingData
 * 运行时读取。这确保即使框架 TilingData 缓存被复用，Kernel 行为仍然正确。
 *
 * lr 缓存碰撞修复：LR_ZERO 模板参数将 lr==0 编码到 TilingKey，
 * 当 LR_ZERO=true 时 Kernel 直接复制 var→out_var（跳过 lr 乘法），
 * 不再依赖 TilingData 中可能被缓存污染的 lr 值。
 */

#include "apply_adagrad_v2d.h"

template <typename D_T_X, bool UPDATE_SLOTS, bool LR_ZERO>
__global__ __aicore__ void apply_adagrad_v2d(
    GM_ADDR var, GM_ADDR accum, GM_ADDR grad,
    GM_ADDR outVar, GM_ADDR outAccum,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyAdagradV2DTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdagradV2DTilingData, tilingData, tiling);
    // 将 UPDATE_SLOTS 和 LR_ZERO 模板参数传递给 Kernel 类：
    // - UPDATE_SLOTS: 编译期常量决定 accum 是否更新（防缓存污染，issue_20260618）
    // - LR_ZERO: 编译期常量决定 lr==0 快速路径（防 lr 缓存碰撞）
    NsApplyAdagradV2D::ApplyAdagradV2DKernel<D_T_X, UPDATE_SLOTS, LR_ZERO> op;
    op.Init(var, accum, grad, outVar, outAccum, &tilingData);
    op.Process();
}

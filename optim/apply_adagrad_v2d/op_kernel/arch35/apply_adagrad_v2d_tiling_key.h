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
 * \file apply_adagrad_v2d_tiling_key.h
 * \brief TilingKey 模板参数定义（ASCENDC_TPL_ARGS_DECL 方式）
 *
 * CACHE-SAFE DESIGN: lr/epsilon 不再是属性，而是标量 Tensor 输入，
 * kernel 从 GM_ADDR 运行时读取，无需 TilingKey 编码 lr 值。
 * LR_ZERO 模板参数已移除（不再需要）。
 *
 * 模板参数：
 *   - D_T_X: 数据类型（float / float16 / bfloat16）
 *   - UPDATE_SLOTS: 是否更新 accum（bool, 0=false / 1=true）
 *
 * TilingKey 编码：3 dtypes × 2 updateSlots = 6 个 Kernel 二进制
 *
 * 禁止使用 TILING_KEY_IS 宏。
 */

#ifndef __APPLY_ADAGRAD_V2D_TILING_KEY_H__
#define __APPLY_ADAGRAD_V2D_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// CPU UT (`__CCE_KT_TEST__`) 走 ICPU_RUN_KF 路径, 直接以非模板 extern "C"
// 入口编译, 不参与 host tiling key 注册; 而 C_DT_FLOAT / ASCENDC_TPL_* 这
// 套宏在 UT 仅依赖的 kernel 头集合里没有定义, 因此在 UT 编译期屏蔽掉这段
// 注册可避免 "C_DT_FLOAT was not declared" 之类的硬错。
#ifndef __CCE_KT_TEST__
ASCENDC_TPL_ARGS_DECL(ApplyAdagradV2d,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_BOOL_DECL(UPDATE_SLOTS, 0, 1)
);

// 3 dtypes × 2 updateSlots = 6 个 TilingKey 组合
ASCENDC_TPL_SEL(
    // FP32 直算路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0)
    ),
    // FP16 升精度路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0)
    ),
    // BF16 升精度路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0)
    ),
);
#endif  // __CCE_KT_TEST__

#endif // __APPLY_ADAGRAD_V2D_TILING_KEY_H__

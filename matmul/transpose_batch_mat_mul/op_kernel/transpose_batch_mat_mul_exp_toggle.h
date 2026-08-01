/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file transpose_batch_mat_mul_exp_toggle.h
 * \brief 临时实验开关：验证 batch 一致性方案（关闭 K 轴错峰）。正式实现请改用 batch_invariant 参数。
 */
#ifndef TRANSPOSE_BATCH_MAT_MUL_EXP_TOGGLE_H
#define TRANSPOSE_BATCH_MAT_MUL_EXP_TOGGLE_H

// ===== 临时实验开关 =====
// 1 = 关闭 K 轴错峰（开启 batch 一致性）：Einsum 置 enShuffleK=0，Base NZ 走非错峰配置
// 0 = 保持原行为（K 轴错峰开）
// 改这一个值后重新编译即可切换。
#define TBMM_EXP_CLOSE_K_SHIFT 1

#endif // TRANSPOSE_BATCH_MAT_MUL_EXP_TOGGLE_H

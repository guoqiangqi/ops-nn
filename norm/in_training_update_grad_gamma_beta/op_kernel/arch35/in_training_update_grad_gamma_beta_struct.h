/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_kernel/arch35/in_training_update_grad_gamma_beta_struct.h
 * =============================================================================
 * Role: TilingKey template-parameter (TPL) declarations for
 *       INTrainingUpdateGradGammaBeta on arch35 (Ascend 950).
 *
 * 实现口径: tiling key 编码 1 — reduction 范式 TPL 双 bool 轴：
 * 注：注释中的 N.N 编号为各文件内部分段/流程编号（对应代码分段注释与函数名），不指向任何仓外文档。
 *   ASCENDC_TPL_ARGS_DECL(isGroup, isEmptyTensor) +
 *   ASCENDC_TPL_SEL 3 块（base `_0` / empty `_2` / group `_1`；key=3 设计性
 *   空位不实例化）。位编码 GET_TPL_TILING_KEY(v_isGroup, v_isEmpty) =
 *   v_isGroup | (v_isEmpty << 1)，key 集 {0,1,2}。
 *
 *   dtype 不进 TilingKey：框架按 REG_OP 输入名生成 DTYPE_RES_GAMMA /
 *   DTYPE_RES_BETA 编译期实例（本算子 fp32 唯一，恒 float）。
 *
 * 与 op_host/arch35/in_training_update_grad_gamma_beta_tiling_arch35.cpp 中的
 * 同款声明保持一致（host 侧用于 SetTilingKey 位编码，kernel 侧驱动 codegen
 * 按 TPL_SEL 组合实例化 `in_training_update_grad_gamma_beta_<key>_mix_aiv`
 * sub-kernel 符号）。
 * =============================================================================
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_STRUCT_H
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_STRUCT_H

#include "ascendc/host_api/tiling/template_argument.h"

// 两个 bool —— isGroup / isEmptyTensor（reduction 范式 TPL 双 bool 轴）。
// dtype 走 DTYPE_RES_GAMMA / DTYPE_RES_BETA 编译期实例化（fp32 唯一，恒 float），
// 与 tilingKey 的 3 个组合（base×1 + empty×1 + group×1）正交。
ASCENDC_TPL_ARGS_DECL(INTrainingUpdateGradGammaBeta,
                      ASCENDC_TPL_BOOL_DECL(isGroup, 0, 1),      // 0 = base/empty，1 = group（A×R 2D 分核）
                      ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1) // 0 = 非空，1 = 空 tensor（EMPTY_A / EMPTY_R 共用）
);

ASCENDC_TPL_SEL(
    // base 模板：GET_TPL_TILING_KEY(0, 0) = 0b00 = 0 → sub-kernel 后缀 _0
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isGroup, 0), ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0)),
    // 空 tensor 模板：GET_TPL_TILING_KEY(0, 1) = 0b10 = 2 → sub-kernel 后缀 _2
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isGroup, 0), ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1)),
    // group 模板（isEmptyTensor 固定 0，与 empty 互斥）：GET_TPL_TILING_KEY(1, 0) = 0b01 = 1 → sub-kernel 后缀 _1
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isGroup, 1), ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0)));

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_STRUCT_H

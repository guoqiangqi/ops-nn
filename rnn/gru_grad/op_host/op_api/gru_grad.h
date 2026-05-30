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
 * \file gru_grad.h
 * \brief 单层单向 GRU 反向 Level0 算子，匹配 GruGrad OpDef 和 kernel 入参
 */
#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_GRU_GRAD_OP_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_GRU_GRAD_OP_H_

#include "opdev/op_executor.h"

namespace l0op {

// 输出索引
constexpr size_t OUT_DX_INDEX = 0;
constexpr size_t OUT_DH_PREV_INDEX = 1;
constexpr size_t OUT_DW_INPUT_INDEX = 2;
constexpr size_t OUT_DW_HIDDEN_INDEX = 3;
constexpr size_t OUT_DB_INPUT_INDEX = 4;
constexpr size_t OUT_DB_HIDDEN_INDEX = 5;
constexpr size_t GRU_GRAD_OUT_NUM = 6;

// 单层 GRU 反向算子 L0 接口
// 输出: {dx, dhPrev, dwInput, dwHidden, dbInput, dbHidden}
// 匹配 GruGrad OpDef 定义和 gru_grad kernel 入参
// dy + dh 分离传入, kernel 内部合并为 grad_h_t
const std::array<const aclTensor *, GRU_GRAD_OUT_NUM> GruGrad(
    const aclTensor *x,         // [T, B, I]
    const aclTensor *wInput,    // [I, 3H]
    const aclTensor *wHidden,   // [H, 3H]
    const aclTensor *initH,     // [1, B, H]
    const aclTensor *outputH,   // [T, B, H]
    const aclTensor *resetGate, // [T, B, H]  重置门
    const aclTensor *updateGate,// [T, B, H]  更新门
    const aclTensor *newGate,   // [T, B, H]  候选隐藏状态
    const aclTensor *hn,        // [T, B, H]  W_hn*h_{t-1}+b_hn
    const aclTensor *dy,        // [T, B, H]  每时刻输出梯度
    const aclTensor *dh,        // [1, B, H]  隐藏状态梯度
    const aclTensor *seqLength, // [T] 或 nullptr（变长序列时有效）
    const char *direction,      // "UNIDIRECTIONAL"
    aclOpExecutor *executor);

}  // namespace l0op
#endif // PTA_NPU_OP_API_INC_LEVEL0_OP_GRU_GRAD_OP_H_

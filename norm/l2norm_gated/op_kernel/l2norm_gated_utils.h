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
 * \file l2norm_gated_utils.h
 * \brief 公共常量定义，供 l2norm_gated 算子使用。
 *
 * 说明：本算子虽名为 l2norm_gated（沿用参考实现 l2norm.h 的代码结构/流水编排），
 * 但其数值语义对齐 Triton layernorm_gated.py 的 layer_norm_fwd_npu，
 * 即做 RMS / LayerNorm 归一化（var = sum/N + eps），而非参考实现的 L2 归一化（不除以 N）。
 * 这是为了保证以 Triton 输出为 golden 的精度验证可通过（见 README 差异项 D1/D2）。
 */
#ifndef L2NORM_GATED_UTILS_H
#define L2NORM_GATED_UTILS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace L2normGated {

using namespace AscendC;

// 张量秩（2D: [rows, groupSize]）。BroadCast 的第 2 个模板参数为张量秩，2D 恒为 2。
constexpr uint64_t BROADCAST_AXIS = 2;
constexpr uint32_t DIM_NUM = 2;

// 对齐常量（与参考实现 l2norm.h 保持一致）。
constexpr uint32_t ALIGN_SIZE = 16;       // 元素级对齐（bf16/fp16: 16 元素 = 32B）
constexpr uint32_t BLOCK_SIZE = 32;       // UB 字节块大小
constexpr uint32_t BLOCK_FLOAT_NUM = 8;   // 32B / sizeof(float)
constexpr uint32_t BLOCK_BF16_NUM = 16;   // 32B / sizeof(bf16)

// 默认 epsilon（实际取值由 tiling 下发，此处仅作兜底）。
constexpr float EPISILON = 1e-6f;

}  // namespace L2normGated
#endif  // L2NORM_GATED_UTILS_H

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_NUMERIC_H
#define CROSS_ENTROPY_LOSS_NUMERIC_H

namespace CrossEntropyLossNumeric {
// exp(-87) ~= 1.6458e-38 > FLT_MIN (1.1755e-38), keeping the Exp input in the
// normal FP32 range. A row maximum always contributes exp(0) = 1, so raising
// very small exp terms to exp(-87) has negligible impact on their FP32 sum.
// This also applies when FP16/BF16 inputs are promoted to FP32 for Exp.
// Clamp *only* the Exp input: log probabilities must use the original x - max
// (without clamping), otherwise masked or very negative logits are corrupted.
constexpr float MIN_EXP_INPUT = -87.0f;
} // namespace CrossEntropyLossNumeric

#endif // CROSS_ENTROPY_LOSS_NUMERIC_H

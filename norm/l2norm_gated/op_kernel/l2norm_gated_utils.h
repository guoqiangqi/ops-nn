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
 * \brief Common constant definitions for the l2norm_gated operator.
 *
 * Note: Although this operator is named l2norm_gated (inherited from the reference implementation
 * l2norm.h's code structure/pipeline), its numerical semantics align with Triton's
 * layernorm_gated.py's layer_norm_fwd_npu, i.e., it performs RMS / LayerNorm normalization
 * (var = sum/N + eps), not the reference implementation's L2 normalization (without dividing by N).
 * This ensures the accuracy verification using Triton output as golden passes (see README D1/D2).
 */
#ifndef L2NORM_GATED_UTILS_H
#define L2NORM_GATED_UTILS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace L2normGated {

using namespace AscendC;

// Tensor rank (2D: [rows, groupSize]). The 2nd template parameter of BroadCast is the tensor rank, always 2 for 2D.
constexpr uint64_t BROADCAST_AXIS = 2;
constexpr uint32_t DIM_NUM = 2;

// Alignment constants (consistent with reference implementation l2norm.h).
constexpr uint32_t ALIGN_SIZE = 16;       // Element-level alignment (bf16/fp16: 16 elements = 32B)
constexpr uint32_t BLOCK_SIZE = 32;       // UB byte block size
constexpr uint32_t BLOCK_FLOAT_NUM = 8;   // 32B / sizeof(float)
constexpr uint32_t BLOCK_BF16_NUM = 16;   // 32B / sizeof(bf16)

// Default epsilon (actual value is delivered by tiling; this is only a fallback).
constexpr float EPISILON = 1e-6f;

}  // namespace L2normGated
#endif  // L2NORM_GATED_UTILS_H

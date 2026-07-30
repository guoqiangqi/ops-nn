/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ApplyAdamV2 TilingData - templated by rank, two volume tiers
#pragma once
#include <cstdint>

// === Operator-specific constants ===
constexpr int64_t kMaxInputSlots  = 12;  // max inputs (var,m,v,lr,beta1,beta2,epsilon,grad,max_grad_norm,global_grad_norm,weight_decay,step_size)
constexpr int64_t kMaxOutputSlots = 3;   // max outputs (var_out, m_out, v_out)
constexpr int64_t kPhysNodes      = 5;   // physical survival nodes P (= TBuf slots)
constexpr int64_t kMaxRank        = 8;   // Maximum supported tensor rank
constexpr int64_t kMaxNDDMA       = 5;   // Maximum NDDMA loop dimensions

struct SplitResult {
    int64_t axis;
    int64_t a_i;
    int64_t a_o;
    int64_t a_i_tail;
};

struct MultiCoreResult {
    int64_t num_cores;
    int64_t total_tiles;
    int64_t tiles_main;
    int64_t cores_tail;
};

template<int64_t kRank>
struct ApplyAdamV2TilingData {
    SplitResult     split;
    MultiCoreResult multicore;
    int64_t         rank;            // actual rank (1~8), read at kernel runtime
    int64_t         per_buf_bytes;   // UB/P aligned down to 32B, kernel uses this for TBuf init
    int64_t         max_bro_shape[kRank];
    int64_t         num_inputs;
    int64_t         num_outputs;
    int64_t         input_shapes [kMaxInputSlots][kRank];
    int64_t         input_strides[kMaxInputSlots][kRank];
    int64_t         output_shapes[kMaxOutputSlots][kRank];
    int64_t         output_strides[kMaxOutputSlots][kRank];
    // === ApplyAdamV2 specific fields ===
    int64_t         adam_mode_flag;  // 0 = adam, 1 = mbart_adam (runtime assertion, compile-time determined by TilingKey)
    float           clip_coeff;      // gradient clipping coefficient (host-precomputed: 1/global_grad_norm or 1.0)
    int64_t         has_max_grad_norm;  // 1 if max_grad_norm optional input is provided, 0 otherwise
    int64_t         has_step_size;      // 1 if step_size optional input is provided, 0 otherwise
    float           step_size_val;      // step_size scalar value (for mbart_adam mode, host-read from GM)
    float           lr_val;             // lr scalar value (host-read from GM, used as fallback for step_size)
    int64_t         per_buf_elems;     // Single buffer elements = per_buf_bytes / sizeof(compute_dtype)
};

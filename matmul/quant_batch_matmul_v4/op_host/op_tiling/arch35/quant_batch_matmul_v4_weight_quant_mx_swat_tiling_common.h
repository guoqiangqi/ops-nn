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
 * \file quant_batch_matmul_v4_weight_quant_mx_swat_tiling_common.h
 * \brief Physical tiling rules shared by SWAT placement and its cost model.
 */
#pragma once

#include <cstdint>

namespace optiling::weight_quant_mx_swat {
// Keep physical boundaries in one place: changing an alignment/window in
// only the scheduler or only the model would invalidate candidate ranking.
// Empirical pipeline costs remain private to the modeling helper.
constexpr uint64_t BLOCK_CUBE_SIZE = 16UL;
constexpr uint64_t NUM_TWO = 2UL;
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
constexpr uint64_t BASEK_LIMIT = 4095UL;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t TAIL_WINDOW_LEN = 4UL;
constexpr uint64_t L1_HALF_SIZE = 256UL * 1024UL;
constexpr uint64_t DATA_SIZE_FP32 = 4UL;
constexpr uint64_t INT4_PACK_NUM = 2UL;
constexpr uint64_t K_ALIGN_SIZE_MX_L1 = 64UL;
constexpr uint64_t K_ALIGN_SIZE_MX_BLOCK = 32UL;

// Preserve the solver's zero-divisor behavior for capacity-limited paths.
inline uint64_t CeilDiv(uint64_t lhs, uint64_t rhs) { return rhs == 0UL ? 0UL : (lhs + rhs - 1UL) / rhs; }

inline uint64_t Align(uint64_t value, uint64_t align) { return align == 0UL ? value : CeilDiv(value, align) * align; }

inline uint64_t FloorAlign(uint64_t value, uint64_t align) { return align == 0UL ? value : value / align * align; }
} // namespace optiling::weight_quant_mx_swat

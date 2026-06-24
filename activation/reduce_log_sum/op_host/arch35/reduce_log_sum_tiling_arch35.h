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
 * \file reduce_log_sum_tiling_arch35.h
 * \brief ReduceLogSum tiling constants and function declarations for arch35
 *
 * Defines the tiling constants per DESIGN.md and declares the main tiling function.
 * Usage:
 *   - Include this header in the tiling implementation file.
 *   - Use TilingReduceLogSumArch35 as the entry point from the OPTILING registration.
 */

#ifndef REDUCE_LOG_SUM_TILING_ARCH35_H
#define REDUCE_LOG_SUM_TILING_ARCH35_H

#include "tiling/tiling_api.h"

namespace ops {

// Maximum number of axes after pattern fusion (ARARARARA = 9 axes max)
static constexpr int32_t kReduceLogSumMaxAxisNumHost = 9;

// Fixed cache buffer size for bisection tree (16 KB)
static constexpr int32_t kReduceLogSumCacheBufBytes = 16 * 1024;

// ─── Reducer constants (sum reducer) ───
// Identity value for sum reducer
static constexpr float kReduceLogSumIdentity = 0.0f;
// ReduceLogSum needs bisection (floating-point catastrophic cancellation)
static constexpr bool kReduceLogSumNeedsBis = true;
// ReduceLogSum is fast path (pre_elewise(0) = cast(0) = 0 = identity)
static constexpr bool kReduceLogSumIsFastPath = true;

// ─── UB buffer configuration constants ───
// Number of preIn reuse slots (main MTE-Vector pipeline, DB=2)
static constexpr int32_t kReduceLogSumNumPreReuse = 1;
// Number of preIn parallel slots (no parallel preIn needed)
static constexpr int32_t kReduceLogSumNumPreParallel = 0;
// Number of output buffers
static constexpr int32_t kReduceLogSumNumOut = 1;
// Number of postIn extra buffers (post-elewise fits within preIn slots)
static constexpr int32_t kReduceLogSumNumPostExtra = 0;
// Double-buffer depth for the main pipeline
static constexpr int32_t kReduceLogSumPreInDbDepth = 2;

} // namespace ops

namespace optiling {

/*!
 * \brief Main tiling function for ReduceLogSum on arch35
 *
 * Complete tiling algorithm following reduce-normal-pattern-design.md.
 * Handles pattern preprocessing, UB partitioning, multi-core splitting,
 * and empty tensor detection.
 *
 * @param context Pointer to tiling context
 * @return ge::GRAPH_SUCCESS on success, ge::GRAPH_FAILED otherwise
 */
ge::graphStatus TilingReduceLogSumArch35(gert::TilingContext* context);

} // namespace optiling

#endif // REDUCE_LOG_SUM_TILING_ARCH35_H

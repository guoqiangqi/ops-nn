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
 * \file index.cpp
 * \brief index full load
 */

#include "arch35/index.h"
#include "arch35/index_perf.h"
#include "arch35/index_simd.h"
#include "arch35/index_full_load.h"
#include "arch35/index_no_continuous.h"
#include "arch35/index_perf_no_continuous.h"
#include "arch35/index_tiling_key.h"
#include "arch35/index_tiling_data.h"

using namespace Index;

template <typename T>
struct GetComputeType {
    using type = typename std::conditional<sizeof(T) == B8, int8_t, T>::type;
};


template <uint32_t X_DTYPE, uint32_t FULL_LOAD_TYPE, uint32_t IS_PERF, uint32_t IS_SIMD, uint32_t IS_NOCON, uint32_t IS_ACCUMULATE>
__global__ __aicore__ void index(GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                                GM_ADDR indices, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
	if (workspace == nullptr) {
		return;
	}
  SetSysWorkspace(workspace);
  GM_ADDR userWS = GetUserWorkspace(workspace);
  if (userWS == nullptr) {
    return;
  }
  TPipe tPipe;
  REGISTER_TILING_DEFAULT(IndexSimdTilingData);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  using updateType = typename GetComputeType<DTYPE_X>::type;

  if constexpr (IS_SIMD == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimdTilingData, tilingData, tiling);
    IndexSimd<DTYPE_INDICES> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, &tilingData);
    op.Process();
  } else if constexpr (FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<DTYPE_X, IndexAssign<DTYPE_X, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<DTYPE_X, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && (IsSameType<DTYPE_X, int8_t>::value || IsSameType<DTYPE_X, uint8_t>::value || IsSameType<DTYPE_X, bool>::value)) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int8_t, IndexAssign<int8_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && (IsSameType<DTYPE_X, int8_t>::value || IsSameType<DTYPE_X, uint8_t>::value || IsSameType<DTYPE_X, bool>::value || IsSameType<DTYPE_X, bfloat16_t>::value || IsSameType<DTYPE_X, float16_t>::value)) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<half, IndexAssign<half, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && (IsSameType<DTYPE_X, int8_t>::value || IsSameType<DTYPE_X, uint8_t>::value || IsSameType<DTYPE_X, bool>::value || IsSameType<DTYPE_X, bfloat16_t>::value || IsSameType<DTYPE_X, float16_t>::value || IsSameType<DTYPE_X, float32_t>::value || IsSameType<DTYPE_X, int32_t>::value)) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<float, IndexAssign<float, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int64_t, IndexAssign<int64_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int4, IndexAssign<int4, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && (IsSameType<DTYPE_X, int8_t>::value || IsSameType<DTYPE_X, uint8_t>::value || IsSameType<DTYPE_X, bool>::value)) {
    Process<int8_t, DTYPE_INDICES, uint64_t>(
        (__gm__ int8_t*)output, (__gm__ int8_t*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && (IsSameType<DTYPE_X, int8_t>::value || IsSameType<DTYPE_X, uint8_t>::value || IsSameType<DTYPE_X, bool>::value || IsSameType<DTYPE_X, bfloat16_t>::value || IsSameType<DTYPE_X, float16_t>::value)) {
    Process<half, DTYPE_INDICES, uint64_t>(
        (__gm__ half*)output, (__gm__ half*)inputX, indices, (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && (IsSameType<DTYPE_X, int8_t>::value || IsSameType<DTYPE_X, uint8_t>::value || IsSameType<DTYPE_X, bool>::value || IsSameType<DTYPE_X, bfloat16_t>::value || IsSameType<DTYPE_X, float16_t>::value || IsSameType<DTYPE_X, float32_t>::value || IsSameType<DTYPE_X, int32_t>::value)) {
    Process<float, DTYPE_INDICES, uint64_t>(
        (__gm__ float*)output, (__gm__ float*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1) {
    Process<int64_t, DTYPE_INDICES, uint64_t>(
        (__gm__ int64_t*)output, (__gm__ int64_t*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_1D) {
      GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
      KernelIndexFullLoad<updateType, int32_t, DTYPE_INDICES, 1, 1> op(tPipe, tilingData);
      op.Init(inputX, indexedSizes, indices, output);
      op.Process();
  } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_2D_MASK_0) {
      GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
      KernelIndexFullLoad<updateType, int32_t, DTYPE_INDICES, 0, DIM2> op(tPipe, tilingData);
      op.Init(inputX, indexedSizes, indices, output);
      op.Process();
  } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_2D_MASK_1) {
      GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
      KernelIndexFullLoad<updateType, int32_t, DTYPE_INDICES, 1, DIM2> op(tPipe, tilingData);
      op.Init(inputX, indexedSizes, indices, output);
      op.Process();
  }
}

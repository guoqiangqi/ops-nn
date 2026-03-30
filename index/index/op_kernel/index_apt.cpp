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
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"


using namespace Index;
// #define INDEX_PERF_B8 1001
// #define INDEX_PERF_B16 1002
// #define INDEX_PERF_B32 1004
// #define INDEX_PERF_B64 1008
// #define INDEX_SIMD 3001
// #define INDEX_PERF_B8_INDEX_INT64 11001
// #define INDEX_PERF_B16_INDEX_INT64 11002
// #define INDEX_PERF_B32_INDEX_INT64 11004
// #define INDEX_PERF_B64_INDEX_INT64 11008
// #define INDEX_B8_INDEX_INT64 10001
// #define INDEX_B16_INDEX_INT64 10002
// #define INDEX_B32_INDEX_INT64 10004
// #define INDEX_B64_INDEX_INT64 10008
// #define INDEX_B128_INDEX_INT64 10016

// #define NOCON_INDEX_B8_INDEX_INT32 20001
// #define NOCON_INDEX_B16_INDEX_INT32 20002
// #define NOCON_INDEX_B32_INDEX_INT32 20004
// #define NOCON_INDEX_B64_INDEX_INT32 20008
// #define NOCON_INDEX_B128_INDEX_INT32 20016
// #define NOCON_INDEX_B8_INDEX_INT64 20101
// #define NOCON_INDEX_B16_INDEX_INT64 20102
// #define NOCON_INDEX_B32_INDEX_INT64 20104
// #define NOCON_INDEX_B64_INDEX_INT64 20108
// #define NOCON_INDEX_B128_INDEX_INT64 20116

// #define NOCON_INDEX_B8_INDEX_INT32_PERF 21001
// #define NOCON_INDEX_B16_INDEX_INT32_PERF 21002
// #define NOCON_INDEX_B32_INDEX_INT32_PERF 21004
// #define NOCON_INDEX_B64_INDEX_INT32_PERF 21008
// #define NOCON_INDEX_B128_INDEX_INT32_PERF 21016
// #define NOCON_INDEX_B8_INDEX_INT64_PERF 21101
// #define NOCON_INDEX_B16_INDEX_INT64_PERF 21102
// #define NOCON_INDEX_B32_INDEX_INT64_PERF 21104
// #define NOCON_INDEX_B64_INDEX_INT64_PERF 21108
// #define NOCON_INDEX_B128_INDEX_INT64_PERF 21116

// #define NOCON_INDEX_B8_INDEX_INT32_OVERLENGTH 30001
// #define NOCON_INDEX_B16_INDEX_INT32_OVERLENGTH 30002
// #define NOCON_INDEX_B32_INDEX_INT32_OVERLENGTH 30004
// #define NOCON_INDEX_B64_INDEX_INT32_OVERLENGTH 30008
// #define NOCON_INDEX_B128_INDEX_INT32_OVERLENGTH 30016
// #define NOCON_INDEX_B8_INDEX_INT64_OVERLENGTH 30101
// #define NOCON_INDEX_B16_INDEX_INT64_OVERLENGTH 30102
// #define NOCON_INDEX_B32_INDEX_INT64_OVERLENGTH 30104
// #define NOCON_INDEX_B64_INDEX_INT64_OVERLENGTH 30108
// #define NOCON_INDEX_B128_INDEX_INT64_OVERLENGTH 30116

// #define NOCON_INDEX_B8_INDEX_INT32_OVERLENGTH_PERF 31001
// #define NOCON_INDEX_B16_INDEX_INT32_OVERLENGTH_PERF 31002
// #define NOCON_INDEX_B32_INDEX_INT32_OVERLENGTH_PERF 31004
// #define NOCON_INDEX_B64_INDEX_INT32_OVERLENGTH_PERF 31008
// #define NOCON_INDEX_B128_INDEX_INT32_OVERLENGTH_PERF 31016
// #define NOCON_INDEX_B8_INDEX_INT64_OVERLENGTH_PERF 31101
// #define NOCON_INDEX_B16_INDEX_INT64_OVERLENGTH_PERF 31102
// #define NOCON_INDEX_B32_INDEX_INT64_OVERLENGTH_PERF 31104
// #define NOCON_INDEX_B64_INDEX_INT64_OVERLENGTH_PERF 31108
// #define NOCON_INDEX_B128_INDEX_INT64_OVERLENGTH_PERF 31116

// #define TILING_KEY_FULL_LOAD_DIM1_MODE1 211
// #define TILING_KEY_FULL_LOAD_DIM2_MODE0 220
// #define TILING_KEY_FULL_LOAD_DIM2_MODE1 221
// #define DIM2 2

template <uint32_t X_DTYPE, uint32_t FULL_LOAD_TYPE, uint32_t IS_PERF, uint32_t IS_SIMD, uint32_t IS_NOCON, uint32_t IS_OVERLENGTH, uint32_t IS_INDEX_INT64>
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
  if constexpr (IS_SIMD == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimdTilingData, tilingData, tiling);
    IndexSimd<DTYPE_INDICES> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, &tilingData);
    op.Process();
  }
  else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int8_t, IndexAssign<int8_t, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<half, IndexAssign<half, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<float, IndexAssign<float, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int64_t, IndexAssign<int64_t, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  }  else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int4, IndexAssign<int4, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int8_t, IndexAssign<int8_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<half, IndexAssign<half, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<float, IndexAssign<float, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int64_t, IndexAssign<int64_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int4, IndexAssign<int4, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int8_t, IndexAssign<int8_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<half, IndexAssign<half, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<float, IndexAssign<float, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int64_t, IndexAssign<int64_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  }  else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int4, IndexAssign<int4, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int8_t, IndexAssign<int8_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<half, IndexAssign<half, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<float, IndexAssign<float, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);  
    KernelIndexNoContiguous<int64_t, IndexAssign<int64_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguous<int4, IndexAssign<int4, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int8_t, DTYPE_INDICES, uint32_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<half, DTYPE_INDICES, uint32_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<float, DTYPE_INDICES, uint32_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int64_t, DTYPE_INDICES, uint32_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  }  else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int4, DTYPE_INDICES, uint32_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int8_t, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<half, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<float, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int64_t, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int4, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int8_t, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<half, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<float, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int64_t, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int4, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int8_t, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<half, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<float, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int64_t, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 1 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 1) {
    GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
    KernelIndexNoContiguousPerf<int4, DTYPE_INDICES, uint64_t> op(tPipe);
    op.Init(output, inputX, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int8_t, IndexAssign<int8_t, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<half, IndexAssign<half, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<float, IndexAssign<float, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int64_t, IndexAssign<int64_t, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int4, IndexAssign<int4, uint32_t>, DTYPE_INDICES, uint32_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int8_t, IndexAssign<int8_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<half, IndexAssign<half, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<float, IndexAssign<float, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int64_t, IndexAssign<int64_t, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B128 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 0 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
    KernelIndex<int4, IndexAssign<int4, uint64_t>, DTYPE_INDICES, uint64_t> op;
    op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData);
    op.Process();
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    Process<int8_t, DTYPE_INDICES, uint32_t>(
        (__gm__ int8_t*)output, (__gm__ int8_t*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    Process<half, DTYPE_INDICES, uint32_t>(
        (__gm__ half*)output, (__gm__ half*)inputX, indices, (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    Process<float, DTYPE_INDICES, uint32_t>(
        (__gm__ float*)output, (__gm__ float*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 0 && IS_INDEX_INT64 == 0) {
    Process<int64_t, DTYPE_INDICES, uint32_t>(
        (__gm__ int64_t*)output, (__gm__ int64_t*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B8 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    Process<int8_t, DTYPE_INDICES, uint64_t>(
        (__gm__ int8_t*)output, (__gm__ int8_t*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B16 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    Process<half, DTYPE_INDICES, uint64_t>(
        (__gm__ half*)output, (__gm__ half*)inputX, indices, (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B32 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    Process<float, DTYPE_INDICES, uint64_t>(
        (__gm__ float*)output, (__gm__ float*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (X_DTYPE == TPL_B64 && FULL_LOAD_TYPE == 0 && IS_NOCON == 0 && IS_PERF == 1 && IS_OVERLENGTH == 1 && IS_INDEX_INT64 == 0) {
    Process<int64_t, DTYPE_INDICES, uint64_t>(
        (__gm__ int64_t*)output, (__gm__ int64_t*)inputX, indices,
        (__gm__ const IndexPerfSimtTilingData* __restrict)tiling);
  } else if constexpr (IsSameType<DTYPE_X, bool>::value) {
      if constexpr (FULL_LOAD_TYPE == FULL_LOAD_1D) {
          GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
          KernelIndexFullLoad<int8_t, int32_t, DTYPE_INDICES, 1, 1> op(tPipe, tilingData);
          op.Init(inputX, indexedSizes, indices, output);
          op.Process();
      } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_2D_MASK_0) {
          GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
          KernelIndexFullLoad<int8_t, int32_t, DTYPE_INDICES, 0, DIM2> op(tPipe, tilingData);
          op.Init(inputX, indexedSizes, indices, output);
          op.Process();
      } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_2D_MASK_1) {
          GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
          KernelIndexFullLoad<int8_t, int32_t, DTYPE_INDICES, 1, DIM2> op(tPipe, tilingData);
          op.Init(inputX, indexedSizes, indices, output);
          op.Process();
      }
  } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_1D) {
      GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
      KernelIndexFullLoad<DTYPE_X, int32_t, DTYPE_INDICES, 1, 1> op(tPipe, tilingData);
      op.Init(inputX, indexedSizes, indices, output);
      op.Process();
  } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_2D_MASK_0) {
      GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
      KernelIndexFullLoad<DTYPE_X, int32_t, DTYPE_INDICES, 0, DIM2> op(tPipe, tilingData);
      op.Init(inputX, indexedSizes, indices, output);
      op.Process();
  } else if constexpr (FULL_LOAD_TYPE == FULL_LOAD_2D_MASK_1) {
      GET_TILING_DATA_WITH_STRUCT(IndexFullLoadTilingData, tilingData, tiling);
      KernelIndexFullLoad<DTYPE_X, int32_t, DTYPE_INDICES, 1, DIM2> op(tPipe, tilingData);
      op.Init(inputX, indexedSizes, indices, output);
      op.Process();
  }
}
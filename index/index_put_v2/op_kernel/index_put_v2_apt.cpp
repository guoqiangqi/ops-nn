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
 * \file index_put_v2.cpp
 * \brief Ascendc IndexPutV2 kernel
 */

#include "../index/arch35/index.h"
#include "../index/arch35/index_no_continuous.h"

using namespace Index;

#define NOCON_INDEX_PUT_V2_UINT8_INT32 20000
#define NOCON_INDEX_PUT_V2_INT8_INT32 20001
#define NOCON_INDEX_PUT_V2_HALF_INT32 20002
#define NOCON_INDEX_PUT_V2_BF16_INT32 20003
#define NOCON_INDEX_PUT_V2_INT32_INT32 20004
#define NOCON_INDEX_PUT_V2_FLOAT_INT32 20005
#define NOCON_INDEX_PUT_V2_INT64_INT32 20008
#define NOCON_INDEX_PUT_V2_BOOL_INT32 20011

#define NOCON_INDEX_PUT_V2_UINT8_INT64 20100
#define NOCON_INDEX_PUT_V2_INT8_INT64 20101
#define NOCON_INDEX_PUT_V2_HALF_INT64 20102
#define NOCON_INDEX_PUT_V2_BF16_INT64 20103
#define NOCON_INDEX_PUT_V2_INT32_INT64 20104
#define NOCON_INDEX_PUT_V2_FLOAT_INT64 20105
#define NOCON_INDEX_PUT_V2_INT64_INT64 20108
#define NOCON_INDEX_PUT_V2_BOOL_INT64 20111

#define SIMT_UINT8_INT32 0
#define SIMT_INT8_INT32 1
#define SIMT_HALF_INT32 2
#define SIMT_BF16_INT32 3
#define SIMT_BF16_IMPROVE_B32_INT32 6
#define SIMT_BF16_IMPROVE_B64_INT32 12
#define SIMT_BF16_IMPROVE_B128_INT32 24
#define SIMT_INT32_INT32 4
#define SIMT_FLOAT_INT32 5
#define SIMT_FLOAT_IMPROVE_B64_INT32 10
#define SIMT_FLOAT_IMPROVE_B128_INT32 20
#define SIMT_INT64_INT32 8
#define SIMT_INT64_IMPROVE_B128_INT32 16
#define SIMT_BOOL_INT32 11

#define SIMT_UINT8_INT64 100
#define SIMT_INT8_INT64 101
#define SIMT_HALF_INT64 102
#define SIMT_BF16_INT64 103
#define SIMT_BF16_IMPROVE_B32_INT64 106
#define SIMT_BF16_IMPROVE_B64_INT64 112
#define SIMT_BF16_IMPROVE_B128_INT64 124
#define SIMT_INT32_INT64 104
#define SIMT_FLOAT_INT64 105
#define SIMT_FLOAT_IMPROVE_B64_INT64 110
#define SIMT_FLOAT_IMPROVE_B128_INT64 120
#define SIMT_INT64_INT64 108
#define SIMT_INT64_IMPROVE_B128_INT64 116
#define SIMT_BOOL_INT64 111


extern "C" __global__ __aicore__ void index_put_v2(GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes,
                                                   GM_ADDR indexedStrides, GM_ADDR indices, GM_ADDR output,
                                                   GM_ADDR workspace, GM_ADDR tiling) {
  if (workspace == nullptr) {
    return;
  }
  SetSysWorkspace(workspace);
  GM_ADDR userWS = GetUserWorkspace(workspace);
  if (userWS == nullptr) {
    return;
  }
  GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, simttilingData, tiling);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  bool isAccumulate = simttilingData.accumulateMode;

  #if ORIG_DTYPE_X == DT_BOOL
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_BOOL_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_BOOL_INT64);
    TILING_KEY_IS(SIMT_BOOL_INT32);
    TILING_KEY_IS(SIMT_HALF_INT32);
    TILING_KEY_IS(SIMT_INT32_INT32);
    TILING_KEY_IS(SIMT_INT64_INT32);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_BOOL_INT64);
    TILING_KEY_IS(SIMT_HALF_INT64);
    TILING_KEY_IS(SIMT_INT32_INT64);
    TILING_KEY_IS(SIMT_INT64_INT64);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT64);
    
    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_BOOL_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bool, IndexPutAdd<bool>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bool, IndexPutAssign<bool>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_BOOL_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bool, IndexPutAdd<bool>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bool, IndexPutAssign<bool>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == SIMT_BOOL_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bool, IndexPutAdd<bool>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bool, IndexPutAssign<bool>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_HALF_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<half, IndexPutAssign<half>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT32_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_BOOL_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bool, IndexPutAdd<bool>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bool, IndexPutAssign<bool>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_HALF_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<half, IndexPutAssign<half>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT32_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif

  #if ORIG_DTYPE_X == DT_BF16
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_BF16_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_BF16_INT64);
    TILING_KEY_IS(SIMT_BF16_INT32);
    TILING_KEY_IS(SIMT_BF16_IMPROVE_B32_INT32);
    TILING_KEY_IS(SIMT_BF16_IMPROVE_B64_INT32);
    TILING_KEY_IS(SIMT_BF16_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_BF16_INT64);
    TILING_KEY_IS(SIMT_BF16_IMPROVE_B32_INT64);
    TILING_KEY_IS(SIMT_BF16_IMPROVE_B64_INT64);
    TILING_KEY_IS(SIMT_BF16_IMPROVE_B128_INT64);
    
    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_BF16_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bfloat16_t, IndexPutAdd<bfloat16_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bfloat16_t, IndexPutAssign<bfloat16_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_BF16_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bfloat16_t, IndexPutAdd<bfloat16_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<bfloat16_t, IndexPutAssign<bfloat16_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == SIMT_BF16_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bfloat16_t, IndexPutAdd<bfloat16_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bfloat16_t, IndexPutAssign<bfloat16_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_BF16_IMPROVE_B32_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_BF16_IMPROVE_B64_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_BF16_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_BF16_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bfloat16_t, IndexPutAdd<bfloat16_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<bfloat16_t, IndexPutAssign<bfloat16_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_BF16_IMPROVE_B32_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_BF16_IMPROVE_B64_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_BF16_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif

  #if ORIG_DTYPE_X == DT_FLOAT16
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_HALF_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_HALF_INT64);
    TILING_KEY_IS(SIMT_HALF_INT32);
    TILING_KEY_IS(SIMT_INT32_INT32);
    TILING_KEY_IS(SIMT_INT64_INT32);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_HALF_INT64);
    TILING_KEY_IS(SIMT_INT32_INT64);
    TILING_KEY_IS(SIMT_INT64_INT64);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT64);
    
    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_HALF_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<half, IndexPutAdd<half>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<half, IndexPutAssign<half>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_HALF_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<half, IndexPutAdd<half>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<half, IndexPutAssign<half>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == SIMT_HALF_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<half, IndexPutAdd<half>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<half, IndexPutAssign<half>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_INT32_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_HALF_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<half, IndexPutAdd<half>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<half, IndexPutAssign<half>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_INT32_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif  

  #if ORIG_DTYPE_X == DT_INT32
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_INT32_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_INT32_INT64);
    TILING_KEY_IS(SIMT_INT32_INT32);
    TILING_KEY_IS(SIMT_INT64_INT32);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_INT32_INT64);
    TILING_KEY_IS(SIMT_INT64_INT64);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT64);
    
    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_INT32_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int32_t, IndexPutAdd<int32_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int32_t, IndexPutAssign<int32_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_INT32_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int32_t, IndexPutAdd<int32_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int32_t, IndexPutAssign<int32_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == SIMT_INT32_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int32_t, IndexPutAdd<int32_t>, int32_t,  uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int32_t, IndexPutAssign<int32_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_INT64_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT32_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int32_t, IndexPutAdd<int32_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int32_t, IndexPutAssign<int32_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_INT64_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif

  #if ORIG_DTYPE_X == DT_FLOAT
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_FLOAT_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_FLOAT_INT64);
    TILING_KEY_IS(SIMT_FLOAT_INT32);
    TILING_KEY_IS(SIMT_FLOAT_IMPROVE_B64_INT32);
    TILING_KEY_IS(SIMT_FLOAT_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_FLOAT_INT64);
    TILING_KEY_IS(SIMT_FLOAT_IMPROVE_B64_INT64);
    TILING_KEY_IS(SIMT_FLOAT_IMPROVE_B128_INT64);
    
    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_FLOAT_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<float, IndexPutAdd<float>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<float, IndexPutAssign<float>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_FLOAT_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<float, IndexPutAdd<float>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<float, IndexPutAssign<float>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == SIMT_FLOAT_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<float, IndexPutAdd<float>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<float, IndexPutAssign<float>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_FLOAT_IMPROVE_B64_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_FLOAT_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_FLOAT_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<float, IndexPutAdd<float>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<float, IndexPutAssign<float>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_FLOAT_IMPROVE_B64_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_FLOAT_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif

  #if ORIG_DTYPE_X == DT_INT64
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_INT64_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_INT64_INT64);
    TILING_KEY_IS(SIMT_INT64_INT32);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_INT64_INT64);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT64);

    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_INT64_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int64_t, IndexPutAdd<int64_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_INT64_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int64_t, IndexPutAdd<int64_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
            KernelIndexNoContiguous<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process(); 
        }
    #elif TILING_KEY_VAR == SIMT_INT64_INT32
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int64_t, IndexPutAdd<int64_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT64
        if(isAccumulate) {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int64_t, IndexPutAdd<int64_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
            KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
            op.Process();
        }
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif

  #if ORIG_DTYPE_X == DT_UINT8
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_UINT8_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_UINT8_INT64);
    TILING_KEY_IS(SIMT_UINT8_INT32);
    TILING_KEY_IS(SIMT_HALF_INT32);
    TILING_KEY_IS(SIMT_INT32_INT32);
    TILING_KEY_IS(SIMT_INT64_INT32);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_UINT8_INT64);
    TILING_KEY_IS(SIMT_HALF_INT64);
    TILING_KEY_IS(SIMT_INT32_INT64);
    TILING_KEY_IS(SIMT_INT64_INT64);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT64);
    
    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_UINT8_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
        KernelIndexNoContiguous<uint8_t, IndexPutAssign<uint8_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_UINT8_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
        KernelIndexNoContiguous<uint8_t, IndexPutAssign<uint8_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_UINT8_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<uint8_t, IndexPutAssign<uint8_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_HALF_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<half, IndexPutAssign<half>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT32_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_UINT8_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<uint8_t, IndexPutAssign<uint8_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_HALF_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<half, IndexPutAssign<half>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT32_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif

  #if ORIG_DTYPE_X == DT_INT8
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_INT8_INT32);
    TILING_KEY_IS(NOCON_INDEX_PUT_V2_INT8_INT64);
    TILING_KEY_IS(SIMT_INT8_INT32);
    TILING_KEY_IS(SIMT_HALF_INT32);
    TILING_KEY_IS(SIMT_INT32_INT32);
    TILING_KEY_IS(SIMT_INT64_INT32);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT32);
    TILING_KEY_IS(SIMT_INT8_INT64);
    TILING_KEY_IS(SIMT_HALF_INT64);
    TILING_KEY_IS(SIMT_INT32_INT64);
    TILING_KEY_IS(SIMT_INT64_INT64);
    TILING_KEY_IS(SIMT_INT64_IMPROVE_B128_INT64);
    
    #if TILING_KEY_VAR == NOCON_INDEX_PUT_V2_INT8_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
        KernelIndexNoContiguous<int8_t, IndexPutAssign<int8_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();       
    #elif TILING_KEY_VAR == NOCON_INDEX_PUT_V2_INT8_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexNonContinuousTilingData, tilingData, tiling);
        KernelIndexNoContiguous<int8_t, IndexPutAssign<int8_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();   
    #elif TILING_KEY_VAR == SIMT_INT8_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int8_t, IndexPutAssign<int8_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_HALF_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<half, IndexPutAssign<half>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT32_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT32
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int32_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT8_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int8_t, IndexPutAssign<int8_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_HALF_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<half, IndexPutAssign<half>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT32_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int32_t, IndexPutAssign<int32_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int64_t, IndexPutAssign<int64_t>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #elif TILING_KEY_VAR == SIMT_INT64_IMPROVE_B128_INT64
        GET_TILING_DATA_WITH_STRUCT(IndexSimtTilingData, tilingData, tiling);
        KernelIndex<int4, IndexPutAssign<int4>, int64_t, uint32_t> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, tilingData, value);
        op.Process();
    #endif
  #endif
}
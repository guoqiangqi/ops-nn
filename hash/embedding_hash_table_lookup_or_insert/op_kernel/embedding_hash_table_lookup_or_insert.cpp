/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_hash_table_lookup_or_insert.cpp
 * \brief embedding_hash_table_lookup_or_insert
 */
#include "./arch35/kernel_lookup_or_insert_general.h"
#include "./arch35/kernel_lookup_or_insert_opt_dim.h"
#include "utils/debug/asc_assert.h"

#define EMBEDDING_HASH_TABLE_LOOKUP_OR_INSERT_TILING_KEY_GENERAL 1001
#define EMBEDDING_HASH_TABLE_LOOKUP_OR_INSERT_TILING_KEY_OPT_DIM 1002
#define EMBEDDING_HASH_TABLE_LOOKUP_OR_INSERT_TILING_KEY_FILTER_ONLY 1003

using namespace Hashtbl;

// With no buckets, only filtered keys that return the default value can be served.
template <uint32_t Threads>
__simt_vf__ __aicore__ LAUNCH_BOUND(Threads) void FillFilteredValues(__gm__ const int64_t* keys, __gm__ float* values,
                                                                     int64_t keyNum, int64_t embeddingDim,
                                                                     int64_t filterKey, float defaultValue,
                                                                     uint32_t coreIdx, uint32_t coreNum)
{
    const int64_t rowsPerCore = blockDim.y;
    for (int64_t row = coreIdx * rowsPerCore + threadIdx.y; row < keyNum; row += coreNum * rowsPerCore) {
        if (keys[row] != filterKey) {
            __asc_simt_vf::__trap();
            return;
        }
        for (int64_t col = threadIdx.x; col < embeddingDim; col += blockDim.x) {
            values[row * embeddingDim + col] = defaultValue;
        }
    }
}

extern "C" __global__ __aicore__ void embedding_hash_table_lookup_or_insert(GM_ADDR tableHandle, GM_ADDR keys,
                                                                            GM_ADDR values, GM_ADDR workspace,
                                                                            GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(EMBEDDING_HASH_TABLE_LOOKUP_OR_INSERT_TILING_KEY_GENERAL)) {
        KernelLookupOrInsertGeneral op(&pipe);
        op.Init(tableHandle, keys, values, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(EMBEDDING_HASH_TABLE_LOOKUP_OR_INSERT_TILING_KEY_OPT_DIM)) {
        KernelLookupOrInsertOptDim op(&pipe);
        op.Init(tableHandle, keys, values, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(EMBEDDING_HASH_TABLE_LOOKUP_OR_INSERT_TILING_KEY_FILTER_ONLY)) {
        asc_vf_call<FillFilteredValues<THREAD_NUM>>(
            dim3{tilingData.threadXNum, tilingData.threadYNum}, reinterpret_cast<__gm__ const int64_t*>(keys),
            reinterpret_cast<__gm__ float*>(values), tilingData.keyNum, tilingData.embeddingDim, tilingData.filterKey,
            tilingData.defaultValue, GetBlockIdx(), GetBlockNum());
    }
    pipe.Reset();
}

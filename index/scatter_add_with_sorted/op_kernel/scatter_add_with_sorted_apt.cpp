/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
* \file scatter_add_with_sorted_apt.cpp
* \brief scatter_add_with_sorted_apt.cpp
*/
#include "arch35/scatter_add_with_sorted_struct.h"
#include "arch35/scatter_add_with_sorted_simd.h"
#include "arch35/scatter_add_with_sorted_simd_determ.h"
#include "arch35/scatter_add_with_sorted_determ_workspace.h"
#include "arch35/scatter_add_with_sorted_simt.h"
#include "arch35/scatter_add_with_sorted_simt_determ.h"

using namespace AscendC;
using namespace ScatterAddWithSorted;

#define TILING_KEY_0 0
#define SIMD_SCATTER_ADD_WITH_SORTED_TENSOR_KEY  20001
#define SIMD_SCATTER_ADD_WITH_SORTED_SCALAR_KEY  20002
#define SIMD_SCATTER_ADD_WITH_SORTED_DETERM_KEY  20003
#define SIMT_SCATTER_ADD_WITH_SORTET_ADDR32_TENSOR  30000
#define SIMT_SCATTER_ADD_WITH_SORTET_ADDR32_SCALAR  30001
#define SIMT_SCATTER_ADD_WITH_SORTET_ADDR64_TENSOR  30010
#define SIMT_SCATTER_ADD_WITH_SORTET_ADDR64_SCALAR  30011
#define SIMT_SCATTER_ADD_WITH_SORTET_ADDR32_DETERM  30100
#define SIMT_SCATTER_ADD_WITH_SORTET_ADDR64_DETERM  30110


template <typename T, typename U>
__aicore__ inline void invokeTemplateSimdDeterm(
    GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR y, GM_ADDR workspace, const ScatterAddWithSortedSimdTilingData* tilingData, AscendC::TPipe& pipeIn)
{
    ScatterAddWithSortedSimdDterm<T, U> op;
    op.Init(var, updates, indices, pos, y, workspace, pipeIn, tilingData);
    op.Process();
    SyncAll();
    pipeIn.Reset();
}
template <typename T, typename U>
__aicore__ inline void invokeTemplateSimdDetermWorkspace(
    GM_ADDR var, GM_ADDR y, GM_ADDR workspace, const ScatterAddWithSortedSimdTilingData* tilingData, AscendC::TPipe& pipeIn)
{
    ScatterAddWithSortedSimdDtermWorkspace<T, U> op;
    op.Init(var, y, workspace, pipeIn, tilingData);
    op.Process();
}

extern "C" __global__ __aicore__ void scatter_add_with_sorted(GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR y,
                                                GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

    if (TILING_KEY_IS(SIMD_SCATTER_ADD_WITH_SORTED_TENSOR_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimdTilingData, tilingData, tiling);
        ScatterAddWithSortedSIMD<DTYPE_VAR, DTYPE_SORTED_INDEX, false> op;
        op.Init(var, updates, indices, pos, y, workspace, pipe, &tilingData);
        op.Process();
    } else if(TILING_KEY_IS(SIMD_SCATTER_ADD_WITH_SORTED_SCALAR_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimdTilingData, tilingData, tiling);
        ScatterAddWithSortedSIMD<DTYPE_VAR, DTYPE_SORTED_INDEX, true> op;
        op.Init(var, updates, indices, pos, y, workspace, pipe, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(SIMD_SCATTER_ADD_WITH_SORTED_DETERM_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimdTilingData, tilingData, tiling);
        invokeTemplateSimdDeterm<DTYPE_VAR, DTYPE_SORTED_INDEX>(var, updates, indices, pos, y, workspace, &tilingData, pipe);
        invokeTemplateSimdDetermWorkspace<DTYPE_VAR, DTYPE_SORTED_INDEX>(var, y, workspace, &tilingData, pipe);

    } else if (TILING_KEY_IS(SIMT_SCATTER_ADD_WITH_SORTET_ADDR32_TENSOR)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimtTilingData, tilingData, tiling);
        if (tilingData.withPos) {
            ScatterAddWithSortedSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint32_t, false, true> op(tilingData);
            op.Init(var, updates, indices, pos);
            op.Process();
        } else {
            ScatterAddWithSortedSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint32_t, false, false> op(tilingData);
            op.Init(var, updates, indices, pos);
            op.Process();
        }
    } else if (TILING_KEY_IS(SIMT_SCATTER_ADD_WITH_SORTET_ADDR32_SCALAR)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimtTilingData, tilingData, tiling);
        ScatterAddWithSortedSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint32_t, true, true> op(tilingData);
        op.Init(var, updates, indices, pos);
        op.Process();
    } else if (TILING_KEY_IS(SIMT_SCATTER_ADD_WITH_SORTET_ADDR64_TENSOR)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimtTilingData, tilingData, tiling);
        if (tilingData.withPos) {
            ScatterAddWithSortedSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint64_t, false, true> op(tilingData);
            op.Init(var, updates, indices, pos);
            op.Process();
        } else {
            ScatterAddWithSortedSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint64_t, false, false> op(tilingData);
            op.Init(var, updates, indices, pos);
            op.Process();
        }
    } else if (TILING_KEY_IS(SIMT_SCATTER_ADD_WITH_SORTET_ADDR64_SCALAR)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimtTilingData, tilingData, tiling);
        ScatterAddWithSortedSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint64_t, true, true> op(tilingData);
        op.Init(var, updates, indices, pos);
        op.Process();
    } else if (TILING_KEY_IS(SIMT_SCATTER_ADD_WITH_SORTET_ADDR32_DETERM)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimtTilingData, tilingData, tiling);
        if (tilingData.withPos) {
            ScatterAddWithSortedDetermSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint32_t, true> op(tilingData);
            op.Init(var, updates, indices, pos, workspace);
            op.Process();
        } else {
            ScatterAddWithSortedDetermSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint32_t, false> op(tilingData);
            op.Init(var, updates, indices, pos, workspace);
            op.Process(); 
        }
    } else if (TILING_KEY_IS(SIMT_SCATTER_ADD_WITH_SORTET_ADDR64_DETERM)) {
        GET_TILING_DATA_WITH_STRUCT(ScatterAddWithSortedSimtTilingData, tilingData, tiling);
        if (tilingData.withPos) {
            ScatterAddWithSortedDetermSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint64_t, true> op(tilingData);
            op.Init(var, updates, indices, pos, workspace);
            op.Process();
        } else {
            ScatterAddWithSortedDetermSIMT<DTYPE_VAR, DTYPE_SORTED_INDEX, uint64_t, false> op(tilingData);
            op.Init(var, updates, indices, pos, workspace);
            op.Process();
        }

    } else if (TILING_KEY_IS(TILING_KEY_0)) {
        return;
    }
}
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
 * \file scatter_nd_update_apt.cpp
 * \brief 5162 (arch51) ScatterNdUpdate kernel entry: ND-DMA path only (see scatter_nd_update_dma.h).
 *        Host tiling (DoOpTilingFor5162Dma) guarantees key 100 + isScatterDataCopy for 5162;
 *        unsupported configurations fail at tiling time, so other keys simply do nothing here.
 */
#include "scatter_nd_update_dma.h"

using namespace ScatterNdUpdateDma51;

#define TILING_KEY_NOT_EXCEED_INT32 100
#define TILING_KEY_EXCEED_INT32 200

// Key 100 pairs int32 offsets with int32 indices; int64 indices always take int64 offsets
// (b32-src + u64-index reg-gather is unavailable on dav-516r2). PostTiling re-sets the key via
// GetTilingKey() (shape-based), so int64 indices may land under key 100 - hence OffsetFor100
// follows the indices width there too.
template <typename IDX_T>
using OffsetFor100 = typename std::conditional<(sizeof(IDX_T) == 8), int64_t, int32_t>::type;

// 5162 backend: fp8/hifloat8 builtin types support pointer operations only. The DMA path is pure
// byte movement (DataCopyPad/ScatterDataCopy), so pun the 1-byte exotic dtypes to uint8_t.
// Type tokens per scripts/util/ascendc_impl_build.py: hifloat8->hifloat8_t, float8_e5m2->fp8_e5m2_t,
// float8_e4m3fn->fp8_e4m3fn_t (bisheng builtin types, always declared).
template <typename T>
struct BytePun {
    using type = T;
};
template <>
struct BytePun<hifloat8_t> {
    using type = uint8_t;
};
template <>
struct BytePun<fp8_e5m2_t> {
    using type = uint8_t;
};
template <>
struct BytePun<fp8_e4m3fn_t> {
    using type = uint8_t;
};
template <typename T>
using PunT = typename BytePun<T>::type;

extern "C" __global__ __aicore__ void scatter_nd_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterNdUpdateRegBaseTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

    if (tilingData.isScatterDataCopy != 1) {
        return;
    }
    if (TILING_KEY_IS(TILING_KEY_NOT_EXCEED_INT32)) {
        ScatterNdUpdateDma<PunT<DTYPE_UPDATES>, DTYPE_INDICES, OffsetFor100<DTYPE_INDICES>> op;
        op.Init(var, indices, updates, varRef, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(TILING_KEY_EXCEED_INT32)) {
        ScatterNdUpdateDma<PunT<DTYPE_UPDATES>, DTYPE_INDICES, int64_t> op;
        op.Init(var, indices, updates, varRef, &tilingData, &pipe);
        op.Process(&tilingData);
    }
}

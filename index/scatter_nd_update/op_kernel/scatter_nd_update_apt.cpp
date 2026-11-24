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
 * \file scatter_nd_update.cpp
 * \brief scatter_nd_update
 */
#include "./arch35/scatter_nd_update_simd.h"
#include "./arch35/scatter_nd_update_simd_mask.h"
#include "./arch35/scatter_nd_update_deterministic_simd.h"
#ifdef __CCE_AICORE_SUPPORT_SIMT__
#include "./arch35/scatter_nd_update_simt.h"
#include "./arch35/scatter_nd_update_simt_sort.h"
#include "./arch35/scatter_nd_update_deterministic_simt.h"
#include "./arch35/scatter_nd_update_fast.h"
#endif
#define TILING_KEY_NOT_EXCEED_INT32 100
#define TILING_KEY_EXCEED_INT32 200

static constexpr uint64_t B8 = 1;

template <typename T>
struct GetComputeType {
#if defined(ASCENDC_CPU_DEBUG) || defined(__CCE_KT_TEST__)
    // CPU 仿真(UT)编译环境不存在 CCE 内建类型 hifloat4x2_t；kernel UT 不实例化 hif4 组合
    //（fast path 门控亦排除 hif4），按元素位宽退化映射，保证 host gcc 可编译
    using type = typename std::conditional<sizeof(T) == B8, int8_t, T>::type;
#else
    using type = typename std::conditional<std::is_same<T, hifloat4x2_t>::value, int8_t, // 优先处理特殊类型
                                           typename std::conditional<sizeof(T) == B8,    // 处理1字节类型
                                                                     int8_t,
                                                                     T // 其他类型保持不变
                                                                     >::type>::type;
#endif
};

using namespace ScatterNdUpdate;

extern "C" __global__ __aicore__ void scatter_nd_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterNdUpdateRegBaseTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using updateType = typename GetComputeType<DTYPE_UPDATES>::type;
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    // 小 shape fast path：tiling 为紧凑 header，无需 GET_TILING_DATA/TPipe，未命中门控的 case 走原路径
    if (TILING_KEY_IS(SCATTER_ND_UPDATE_FAST_TILING_KEY)) {
        ScatterNdUpdate::ScatterNdUpdateFastCompute<updateType, DTYPE_INDICES>(varRef, indices, updates, tiling);
        return;
    }
#endif
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(TILING_KEY_NOT_EXCEED_INT32)) {
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#endif
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        } else if (tilingData.isSimtWithSort == 1) {
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#endif
        }
    } else if (TILING_KEY_IS(TILING_KEY_EXCEED_INT32) && tilingData.outputStorageShapeSize < INT32_MAX) {
        // outputStorageShapeSize 在 int32 范围内不需要升精度，使用 DTYPE_INDICES 作为 OFFSET_T
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#endif
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        } else if (tilingData.isSimtWithSort == 1) {
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#endif
        }
    } else if (TILING_KEY_IS(TILING_KEY_EXCEED_INT32)) {
        // outputStorageShapeSize 超出 int32 范围，必须使用 int64_t 作为 OFFSET_T
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#endif
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        } else if (tilingData.isSimtWithSort == 1) {
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
#endif
        }
    }
}

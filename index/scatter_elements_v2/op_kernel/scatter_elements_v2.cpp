/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_elements_v2.cpp
 * \brief
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 220
#include "scatter_elements_v2_310p.h"
#else
#include "scatter_elements_v2.h"
#include "scatter_elements_v2_low_memory/exec_transpose_and_scatter_elements.h"

__aicore__ inline bool IsCacheOpTiling(const ScatterElementsV2TilingData* tiling_data)
{
    return tiling_data->coreNums != 0 || tiling_data->xDim0 != 0 || tiling_data->xDim1 != 0 ||
           tiling_data->indicesDim0 != 0 || tiling_data->indicesDim1 != 0 ||
           tiling_data->updatesDim0 != 0 || tiling_data->updatesDim1 != 0;
}

template <typename T, typename U, uint32_t MODE, bool IsScalar, bool INCLUDE_SELF>
__aicore__ inline void ExecCacheScatterOp(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                          ScatterElementsV2TilingData* tiling_data,
                                          AscendC::TPipe* pipe, GM_ADDR workspace) {
    if constexpr (MODE == 1) {
        if constexpr (!(std::is_same<T, int32_t>::value || std::is_same<T, float>::value ||
                        std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value)) {
            return;
        }
    }
    ScatterElementsV2NS::ExecTransposeAndScatterElements<T, U, MODE, IsScalar, INCLUDE_SELF> op;
    op.Init(var, indices, updates, tiling_data, pipe, GetUserWorkspace(workspace));
    op.Process();
}

template <typename T, typename U, uint32_t MODE, bool INCLUDE_SELF>
__aicore__ inline void ExecLegacyScatterOp(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                           ScatterElementsV2TilingData* tiling_data,
                                           AscendC::TPipe* pipe) {
    KernelScatterElementsV2<T, U, MODE, INCLUDE_SELF> op;
    op.Init(tiling_data, pipe, var, indices, updates);
    if (tiling_data->modeFlag == SMALL_MODE) {
        op.ProcessSmall();
    } else {
        op.ProcessScatter();
    }
}

template <typename T, typename U, uint32_t MODE, bool IsScalar, bool INCLUDE_SELF>
__aicore__ inline void ExecScatterOpImpl(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                         ScatterElementsV2TilingData* tiling_data,
                                         AscendC::TPipe* pipe, GM_ADDR workspace) {
    if (IsCacheOpTiling(tiling_data)) {
        ExecCacheScatterOp<T, U, MODE, IsScalar, INCLUDE_SELF>(var, indices, updates, tiling_data, pipe, workspace);
    } else {
        ExecLegacyScatterOp<T, U, MODE, INCLUDE_SELF>(var, indices, updates, tiling_data, pipe);
    }
}

template <typename T, typename U, uint32_t MODE, bool IsScalar>
__aicore__ inline void ExecScatterOp(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                     ScatterElementsV2TilingData* tiling_data,
                                     AscendC::TPipe* pipe, GM_ADDR workspace) {
    if (tiling_data->includeSelf != 0) {
        ExecScatterOpImpl<T, U, MODE, IsScalar, true>(var, indices, updates, tiling_data, pipe, workspace);
    } else {
        ExecScatterOpImpl<T, U, MODE, IsScalar, false>(var, indices, updates, tiling_data, pipe, workspace);
    }
}
#endif

#define CALL_OP_IMPL(T, U, MODE)                                                             \
    do {                                                                                     \
        ExecScatterOp<T, U, MODE, false>(var, indices, updates, tilingDevice, pipe, workspace); \
    } while (0)

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ >= 220
#if defined(DTYPE_VAR) && defined(DTYPE_INDICES)
#define SCATTER_PP_CAT_INNER(a, b) a##b
#define SCATTER_PP_CAT(a, b) SCATTER_PP_CAT_INNER(a, b)
#define SCATTER_VAR_IS_FLOAT SCATTER_PP_CAT(SCATTER_VAR_IS_FLOAT_, DTYPE_VAR)
#define SCATTER_VAR_IS_HALF SCATTER_PP_CAT(SCATTER_VAR_IS_HALF_, DTYPE_VAR)
#define SCATTER_VAR_IS_INT32 SCATTER_PP_CAT(SCATTER_VAR_IS_INT32_, DTYPE_VAR)
#define SCATTER_VAR_IS_UINT8 SCATTER_PP_CAT(SCATTER_VAR_IS_UINT8_, DTYPE_VAR)
#define SCATTER_VAR_IS_INT8 SCATTER_PP_CAT(SCATTER_VAR_IS_INT8_, DTYPE_VAR)
#define SCATTER_VAR_IS_BF16 SCATTER_PP_CAT(SCATTER_VAR_IS_BF16_, DTYPE_VAR)
#define SCATTER_INDICES_IS_I32 SCATTER_PP_CAT(SCATTER_INDICES_IS_I32_, DTYPE_INDICES)
#define SCATTER_INDICES_IS_I64 SCATTER_PP_CAT(SCATTER_INDICES_IS_I64_, DTYPE_INDICES)
#define SCATTER_VAR_IS_FLOAT_float 1
#define SCATTER_VAR_IS_FLOAT_half 0
#define SCATTER_VAR_IS_FLOAT_int32_t 0
#define SCATTER_VAR_IS_FLOAT_uint8_t 0
#define SCATTER_VAR_IS_FLOAT_int8_t 0
#define SCATTER_VAR_IS_FLOAT_bfloat16_t 0
#define SCATTER_VAR_IS_HALF_float 0
#define SCATTER_VAR_IS_HALF_half 1
#define SCATTER_VAR_IS_HALF_int32_t 0
#define SCATTER_VAR_IS_HALF_uint8_t 0
#define SCATTER_VAR_IS_HALF_int8_t 0
#define SCATTER_VAR_IS_HALF_bfloat16_t 0
#define SCATTER_VAR_IS_INT32_float 0
#define SCATTER_VAR_IS_INT32_half 0
#define SCATTER_VAR_IS_INT32_int32_t 1
#define SCATTER_VAR_IS_INT32_uint8_t 0
#define SCATTER_VAR_IS_INT32_int8_t 0
#define SCATTER_VAR_IS_INT32_bfloat16_t 0
#define SCATTER_VAR_IS_UINT8_float 0
#define SCATTER_VAR_IS_UINT8_half 0
#define SCATTER_VAR_IS_UINT8_int32_t 0
#define SCATTER_VAR_IS_UINT8_uint8_t 1
#define SCATTER_VAR_IS_UINT8_int8_t 0
#define SCATTER_VAR_IS_UINT8_bfloat16_t 0
#define SCATTER_VAR_IS_INT8_float 0
#define SCATTER_VAR_IS_INT8_half 0
#define SCATTER_VAR_IS_INT8_int32_t 0
#define SCATTER_VAR_IS_INT8_uint8_t 0
#define SCATTER_VAR_IS_INT8_int8_t 1
#define SCATTER_VAR_IS_INT8_bfloat16_t 0
#define SCATTER_VAR_IS_BF16_float 0
#define SCATTER_VAR_IS_BF16_half 0
#define SCATTER_VAR_IS_BF16_int32_t 0
#define SCATTER_VAR_IS_BF16_uint8_t 0
#define SCATTER_VAR_IS_BF16_int8_t 0
#define SCATTER_VAR_IS_BF16_bfloat16_t 1
#define SCATTER_INDICES_IS_I32_int32_t 1
#define SCATTER_INDICES_IS_I32_int64_t 0
#define SCATTER_INDICES_IS_I64_int32_t 0
#define SCATTER_INDICES_IS_I64_int64_t 1
#define ENABLE_SCATTER_FLOAT_I32 (SCATTER_VAR_IS_FLOAT && SCATTER_INDICES_IS_I32)
#define ENABLE_SCATTER_FLOAT_I64 (SCATTER_VAR_IS_FLOAT && SCATTER_INDICES_IS_I64)
#define ENABLE_SCATTER_HALF_I32 (SCATTER_VAR_IS_HALF && SCATTER_INDICES_IS_I32)
#define ENABLE_SCATTER_HALF_I64 (SCATTER_VAR_IS_HALF && SCATTER_INDICES_IS_I64)
#define ENABLE_SCATTER_INT32_I32 (SCATTER_VAR_IS_INT32 && SCATTER_INDICES_IS_I32)
#define ENABLE_SCATTER_INT32_I64 (SCATTER_VAR_IS_INT32 && SCATTER_INDICES_IS_I64)
#define ENABLE_SCATTER_UINT8_I32 (SCATTER_VAR_IS_UINT8 && SCATTER_INDICES_IS_I32)
#define ENABLE_SCATTER_UINT8_I64 (SCATTER_VAR_IS_UINT8 && SCATTER_INDICES_IS_I64)
#define ENABLE_SCATTER_INT8_I32 (SCATTER_VAR_IS_INT8 && SCATTER_INDICES_IS_I32)
#define ENABLE_SCATTER_INT8_I64 (SCATTER_VAR_IS_INT8 && SCATTER_INDICES_IS_I64)
#define ENABLE_SCATTER_BF16_I32 (SCATTER_VAR_IS_BF16 && SCATTER_INDICES_IS_I32)
#define ENABLE_SCATTER_BF16_I64 (SCATTER_VAR_IS_BF16 && SCATTER_INDICES_IS_I64)
#else
#define ENABLE_SCATTER_FLOAT_I32 1
#define ENABLE_SCATTER_FLOAT_I64 1
#define ENABLE_SCATTER_HALF_I32 1
#define ENABLE_SCATTER_HALF_I64 1
#define ENABLE_SCATTER_INT32_I32 1
#define ENABLE_SCATTER_INT32_I64 1
#define ENABLE_SCATTER_UINT8_I32 1
#define ENABLE_SCATTER_UINT8_I64 1
#define ENABLE_SCATTER_INT8_I32 1
#define ENABLE_SCATTER_INT8_I64 1
#define ENABLE_SCATTER_BF16_I32 1
#define ENABLE_SCATTER_BF16_I64 1
#endif

#if defined(REDUCTION_MODE_KEY)
#if REDUCTION_MODE_KEY == 1
#define ENABLE_SCATTER_MODE_1 1
#define ENABLE_SCATTER_MODE_2 0
#define ENABLE_SCATTER_MODE_3 0
#define ENABLE_SCATTER_MODE_4 0
#define ENABLE_SCATTER_MODE_5 0
#define ENABLE_SCATTER_MODE_6 0
#elif REDUCTION_MODE_KEY == 2
#define ENABLE_SCATTER_MODE_1 0
#define ENABLE_SCATTER_MODE_2 1
#define ENABLE_SCATTER_MODE_3 0
#define ENABLE_SCATTER_MODE_4 0
#define ENABLE_SCATTER_MODE_5 0
#define ENABLE_SCATTER_MODE_6 0
#elif REDUCTION_MODE_KEY == 3
#define ENABLE_SCATTER_MODE_1 0
#define ENABLE_SCATTER_MODE_2 0
#define ENABLE_SCATTER_MODE_3 1
#define ENABLE_SCATTER_MODE_4 0
#define ENABLE_SCATTER_MODE_5 0
#define ENABLE_SCATTER_MODE_6 0
#elif REDUCTION_MODE_KEY == 4
#define ENABLE_SCATTER_MODE_1 0
#define ENABLE_SCATTER_MODE_2 0
#define ENABLE_SCATTER_MODE_3 0
#define ENABLE_SCATTER_MODE_4 1
#define ENABLE_SCATTER_MODE_5 0
#define ENABLE_SCATTER_MODE_6 0
#elif REDUCTION_MODE_KEY == 5
#define ENABLE_SCATTER_MODE_1 0
#define ENABLE_SCATTER_MODE_2 0
#define ENABLE_SCATTER_MODE_3 0
#define ENABLE_SCATTER_MODE_4 0
#define ENABLE_SCATTER_MODE_5 1
#define ENABLE_SCATTER_MODE_6 0
#elif REDUCTION_MODE_KEY == 6
#define ENABLE_SCATTER_MODE_1 0
#define ENABLE_SCATTER_MODE_2 0
#define ENABLE_SCATTER_MODE_3 0
#define ENABLE_SCATTER_MODE_4 0
#define ENABLE_SCATTER_MODE_5 0
#define ENABLE_SCATTER_MODE_6 1
#else
#define ENABLE_SCATTER_MODE_1 1
#define ENABLE_SCATTER_MODE_2 1
#define ENABLE_SCATTER_MODE_3 1
#define ENABLE_SCATTER_MODE_4 1
#define ENABLE_SCATTER_MODE_5 1
#define ENABLE_SCATTER_MODE_6 1
#endif
#else
#define ENABLE_SCATTER_MODE_1 1
#define ENABLE_SCATTER_MODE_2 1
#define ENABLE_SCATTER_MODE_3 1
#define ENABLE_SCATTER_MODE_4 1
#define ENABLE_SCATTER_MODE_5 1
#define ENABLE_SCATTER_MODE_6 1
#endif

#define DISPATCH_SCATTER_KEY(KEY, T, U, MODE) \
    if (TILING_KEY_IS(KEY)) {                 \
        CALL_OP_IMPL(T, U, MODE);             \
    }
#endif

#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 220
#if (defined(DTYPE_VAR))
__aicore__ inline void Dispatch310PScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   ScatterElementsV2TilingData* tilingDevice,
                                                   AscendC::TPipe* pipe)
{
    if (TILING_KEY_IS(0)) {
        ScatterElementsV2310PNS::scatter_elements_v2_310p_split_m<DTYPE_VAR, DTYPE_INDICES>(
            var, indices, updates, tilingDevice, pipe);
    } else if (TILING_KEY_IS(1)) {
        ScatterElementsV2310PNS::scatter_elements_v2_310p_multy_m<DTYPE_VAR, DTYPE_INDICES>(
            var, indices, updates, tilingDevice, pipe);
    }
}
#endif
#else
#if ENABLE_SCATTER_FLOAT_I32 || ENABLE_SCATTER_FLOAT_I64
__aicore__ inline void DispatchFloatScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                    ScatterElementsV2TilingData* tilingDevice,
                                                    AscendC::TPipe* pipe, GM_ADDR workspace)
{
#if ENABLE_SCATTER_FLOAT_I32
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(111, float, int, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(112, float, int, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(113, float, int, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(114, float, int, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(115, float, int, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(116, float, int, 6);
    #endif
#endif
#if ENABLE_SCATTER_FLOAT_I64
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(121, float, long, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(122, float, long, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(123, float, long, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(124, float, long, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(125, float, long, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(126, float, long, 6);
    #endif
#endif
}
#endif

#if ENABLE_SCATTER_HALF_I32 || ENABLE_SCATTER_HALF_I64
__aicore__ inline void DispatchHalfScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   ScatterElementsV2TilingData* tilingDevice,
                                                   AscendC::TPipe* pipe, GM_ADDR workspace)
{
#if ENABLE_SCATTER_HALF_I32
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(211, half, int, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(212, half, int, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(213, half, int, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(214, half, int, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(215, half, int, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(216, half, int, 6);
    #endif
#endif
#if ENABLE_SCATTER_HALF_I64
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(221, half, long, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(222, half, long, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(223, half, long, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(224, half, long, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(225, half, long, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(226, half, long, 6);
    #endif
#endif
}
#endif

#if ENABLE_SCATTER_INT32_I32 || ENABLE_SCATTER_INT32_I64
__aicore__ inline void DispatchIntScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                  ScatterElementsV2TilingData* tilingDevice,
                                                  AscendC::TPipe* pipe, GM_ADDR workspace)
{
#if ENABLE_SCATTER_INT32_I32
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(311, int, int, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(312, int, int, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(313, int, int, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(314, int, int, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(315, int, int, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(316, int, int, 6);
    #endif
#endif
#if ENABLE_SCATTER_INT32_I64
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(321, int, long, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(322, int, long, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(323, int, long, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(324, int, long, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(325, int, long, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(326, int, long, 6);
    #endif
#endif
}
#endif

#if ENABLE_SCATTER_UINT8_I32 || ENABLE_SCATTER_UINT8_I64
__aicore__ inline void DispatchUint8ScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                    ScatterElementsV2TilingData* tilingDevice,
                                                    AscendC::TPipe* pipe, GM_ADDR workspace)
{
#if ENABLE_SCATTER_UINT8_I32
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(411, uint8_t, int, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(412, uint8_t, int, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(413, uint8_t, int, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(414, uint8_t, int, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(415, uint8_t, int, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(416, uint8_t, int, 6);
    #endif
#endif
#if ENABLE_SCATTER_UINT8_I64
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(421, uint8_t, long, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(422, uint8_t, long, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(423, uint8_t, long, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(424, uint8_t, long, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(425, uint8_t, long, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(426, uint8_t, long, 6);
    #endif
#endif
}
#endif

#if ENABLE_SCATTER_INT8_I32 || ENABLE_SCATTER_INT8_I64
__aicore__ inline void DispatchInt8ScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   ScatterElementsV2TilingData* tilingDevice,
                                                   AscendC::TPipe* pipe, GM_ADDR workspace)
{
#if ENABLE_SCATTER_INT8_I32
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(511, int8_t, int, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(512, int8_t, int, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(513, int8_t, int, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(514, int8_t, int, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(515, int8_t, int, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(516, int8_t, int, 6);
    #endif
#endif
#if ENABLE_SCATTER_INT8_I64
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(521, int8_t, long, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(522, int8_t, long, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(523, int8_t, long, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(524, int8_t, long, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(525, int8_t, long, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(526, int8_t, long, 6);
    #endif
#endif
}
#endif

#if ENABLE_SCATTER_BF16_I32 || ENABLE_SCATTER_BF16_I64
__aicore__ inline void DispatchBf16ScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   ScatterElementsV2TilingData* tilingDevice,
                                                   AscendC::TPipe* pipe, GM_ADDR workspace)
{
#if ENABLE_SCATTER_BF16_I32
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(611, bfloat16_t, int, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(612, bfloat16_t, int, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(613, bfloat16_t, int, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(614, bfloat16_t, int, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(615, bfloat16_t, int, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(616, bfloat16_t, int, 6);
    #endif
#endif
#if ENABLE_SCATTER_BF16_I64
    #if ENABLE_SCATTER_MODE_1
    DISPATCH_SCATTER_KEY(621, bfloat16_t, long, 1);
    #endif
    #if ENABLE_SCATTER_MODE_2
    DISPATCH_SCATTER_KEY(622, bfloat16_t, long, 2);
    #endif
    #if ENABLE_SCATTER_MODE_3
    DISPATCH_SCATTER_KEY(623, bfloat16_t, long, 3);
    #endif
    #if ENABLE_SCATTER_MODE_4
    DISPATCH_SCATTER_KEY(624, bfloat16_t, long, 4);
    #endif
    #if ENABLE_SCATTER_MODE_5
    DISPATCH_SCATTER_KEY(625, bfloat16_t, long, 5);
    #endif
    #if ENABLE_SCATTER_MODE_6
    DISPATCH_SCATTER_KEY(626, bfloat16_t, long, 6);
    #endif
#endif
}
#endif
#endif

extern "C" __global__ __aicore__ void scatter_elements_v2(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    ScatterElementsV2TilingData* __restrict tilingDevice = &tiling_data;
    AscendC::TPipe pipe;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 220
#if (defined(DTYPE_VAR))
    Dispatch310PScatterElements(var, indices, updates, tilingDevice, &pipe);
#endif
#else
#if ENABLE_SCATTER_FLOAT_I32 || ENABLE_SCATTER_FLOAT_I64
    DispatchFloatScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
#endif
#if ENABLE_SCATTER_HALF_I32 || ENABLE_SCATTER_HALF_I64
    DispatchHalfScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
#endif
#if ENABLE_SCATTER_INT32_I32 || ENABLE_SCATTER_INT32_I64
    DispatchIntScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
#endif
#if ENABLE_SCATTER_UINT8_I32 || ENABLE_SCATTER_UINT8_I64
    DispatchUint8ScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
#endif
#if ENABLE_SCATTER_INT8_I32 || ENABLE_SCATTER_INT8_I64
    DispatchInt8ScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
#endif
#if ENABLE_SCATTER_BF16_I32 || ENABLE_SCATTER_BF16_I64
    DispatchBf16ScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
#endif
#endif
}

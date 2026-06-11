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
__aicore__ inline void DispatchFloatScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                    ScatterElementsV2TilingData* tilingDevice,
                                                    AscendC::TPipe* pipe, GM_ADDR workspace)
{
    if (TILING_KEY_IS(111)) {
        CALL_OP_IMPL(float, int, 1);
    } else if (TILING_KEY_IS(112)) {
        CALL_OP_IMPL(float, int, 2);
    } else if (TILING_KEY_IS(113)) {
        CALL_OP_IMPL(float, int, 3);
    } else if (TILING_KEY_IS(114)) {
        CALL_OP_IMPL(float, int, 4);
    } else if (TILING_KEY_IS(115)) {
        CALL_OP_IMPL(float, int, 5);
    } else if (TILING_KEY_IS(116)) {
        CALL_OP_IMPL(float, int, 6);
    } else if (TILING_KEY_IS(121)) {
        CALL_OP_IMPL(float, long, 1);
    } else if (TILING_KEY_IS(122)) {
        CALL_OP_IMPL(float, long, 2);
    } else if (TILING_KEY_IS(123)) {
        CALL_OP_IMPL(float, long, 3);
    } else if (TILING_KEY_IS(124)) {
        CALL_OP_IMPL(float, long, 4);
    } else if (TILING_KEY_IS(125)) {
        CALL_OP_IMPL(float, long, 5);
    } else if (TILING_KEY_IS(126)) {
        CALL_OP_IMPL(float, long, 6);
    }
}

__aicore__ inline void DispatchHalfScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   ScatterElementsV2TilingData* tilingDevice,
                                                   AscendC::TPipe* pipe, GM_ADDR workspace)
{
    if (TILING_KEY_IS(211)) {
        CALL_OP_IMPL(half, int, 1);
    } else if (TILING_KEY_IS(212)) {
        CALL_OP_IMPL(half, int, 2);
    } else if (TILING_KEY_IS(213)) {
        CALL_OP_IMPL(half, int, 3);
    } else if (TILING_KEY_IS(214)) {
        CALL_OP_IMPL(half, int, 4);
    } else if (TILING_KEY_IS(215)) {
        CALL_OP_IMPL(half, int, 5);
    } else if (TILING_KEY_IS(216)) {
        CALL_OP_IMPL(half, int, 6);
    } else if (TILING_KEY_IS(221)) {
        CALL_OP_IMPL(half, long, 1);
    } else if (TILING_KEY_IS(222)) {
        CALL_OP_IMPL(half, long, 2);
    } else if (TILING_KEY_IS(223)) {
        CALL_OP_IMPL(half, long, 3);
    } else if (TILING_KEY_IS(224)) {
        CALL_OP_IMPL(half, long, 4);
    } else if (TILING_KEY_IS(225)) {
        CALL_OP_IMPL(half, long, 5);
    } else if (TILING_KEY_IS(226)) {
        CALL_OP_IMPL(half, long, 6);
    }
}

__aicore__ inline void DispatchIntScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                  ScatterElementsV2TilingData* tilingDevice,
                                                  AscendC::TPipe* pipe, GM_ADDR workspace)
{
    if (TILING_KEY_IS(311)) {
        CALL_OP_IMPL(int, int, 1);
    } else if (TILING_KEY_IS(312)) {
        CALL_OP_IMPL(int, int, 2);
    } else if (TILING_KEY_IS(313)) {
        CALL_OP_IMPL(int, int, 3);
    } else if (TILING_KEY_IS(314)) {
        CALL_OP_IMPL(int, int, 4);
    } else if (TILING_KEY_IS(315)) {
        CALL_OP_IMPL(int, int, 5);
    } else if (TILING_KEY_IS(316)) {
        CALL_OP_IMPL(int, int, 6);
    } else if (TILING_KEY_IS(321)) {
        CALL_OP_IMPL(int, long, 1);
    } else if (TILING_KEY_IS(322)) {
        CALL_OP_IMPL(int, long, 2);
    } else if (TILING_KEY_IS(323)) {
        CALL_OP_IMPL(int, long, 3);
    } else if (TILING_KEY_IS(324)) {
        CALL_OP_IMPL(int, long, 4);
    } else if (TILING_KEY_IS(325)) {
        CALL_OP_IMPL(int, long, 5);
    } else if (TILING_KEY_IS(326)) {
        CALL_OP_IMPL(int, long, 6);
    }
}

__aicore__ inline void DispatchUint8ScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                    ScatterElementsV2TilingData* tilingDevice,
                                                    AscendC::TPipe* pipe, GM_ADDR workspace)
{
    if (TILING_KEY_IS(411)) {
        CALL_OP_IMPL(uint8_t, int, 1);
    } else if (TILING_KEY_IS(412)) {
        CALL_OP_IMPL(uint8_t, int, 2);
    } else if (TILING_KEY_IS(413)) {
        CALL_OP_IMPL(uint8_t, int, 3);
    } else if (TILING_KEY_IS(414)) {
        CALL_OP_IMPL(uint8_t, int, 4);
    } else if (TILING_KEY_IS(415)) {
        CALL_OP_IMPL(uint8_t, int, 5);
    } else if (TILING_KEY_IS(416)) {
        CALL_OP_IMPL(uint8_t, int, 6);
    } else if (TILING_KEY_IS(421)) {
        CALL_OP_IMPL(uint8_t, long, 1);
    } else if (TILING_KEY_IS(422)) {
        CALL_OP_IMPL(uint8_t, long, 2);
    } else if (TILING_KEY_IS(423)) {
        CALL_OP_IMPL(uint8_t, long, 3);
    } else if (TILING_KEY_IS(424)) {
        CALL_OP_IMPL(uint8_t, long, 4);
    } else if (TILING_KEY_IS(425)) {
        CALL_OP_IMPL(uint8_t, long, 5);
    } else if (TILING_KEY_IS(426)) {
        CALL_OP_IMPL(uint8_t, long, 6);
    }
}

__aicore__ inline void DispatchInt8ScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   ScatterElementsV2TilingData* tilingDevice,
                                                   AscendC::TPipe* pipe, GM_ADDR workspace)
{
    if (TILING_KEY_IS(511)) {
        CALL_OP_IMPL(int8_t, int, 1);
    } else if (TILING_KEY_IS(512)) {
        CALL_OP_IMPL(int8_t, int, 2);
    } else if (TILING_KEY_IS(513)) {
        CALL_OP_IMPL(int8_t, int, 3);
    } else if (TILING_KEY_IS(514)) {
        CALL_OP_IMPL(int8_t, int, 4);
    } else if (TILING_KEY_IS(515)) {
        CALL_OP_IMPL(int8_t, int, 5);
    } else if (TILING_KEY_IS(516)) {
        CALL_OP_IMPL(int8_t, int, 6);
    } else if (TILING_KEY_IS(521)) {
        CALL_OP_IMPL(int8_t, long, 1);
    } else if (TILING_KEY_IS(522)) {
        CALL_OP_IMPL(int8_t, long, 2);
    } else if (TILING_KEY_IS(523)) {
        CALL_OP_IMPL(int8_t, long, 3);
    } else if (TILING_KEY_IS(524)) {
        CALL_OP_IMPL(int8_t, long, 4);
    } else if (TILING_KEY_IS(525)) {
        CALL_OP_IMPL(int8_t, long, 5);
    } else if (TILING_KEY_IS(526)) {
        CALL_OP_IMPL(int8_t, long, 6);
    }
}

__aicore__ inline void DispatchBf16ScatterElements(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   ScatterElementsV2TilingData* tilingDevice,
                                                   AscendC::TPipe* pipe, GM_ADDR workspace)
{
    if (TILING_KEY_IS(611)) {
        CALL_OP_IMPL(bfloat16_t, int, 1);
    } else if (TILING_KEY_IS(612)) {
        CALL_OP_IMPL(bfloat16_t, int, 2);
    } else if (TILING_KEY_IS(613)) {
        CALL_OP_IMPL(bfloat16_t, int, 3);
    } else if (TILING_KEY_IS(614)) {
        CALL_OP_IMPL(bfloat16_t, int, 4);
    } else if (TILING_KEY_IS(615)) {
        CALL_OP_IMPL(bfloat16_t, int, 5);
    } else if (TILING_KEY_IS(616)) {
        CALL_OP_IMPL(bfloat16_t, int, 6);
    } else if (TILING_KEY_IS(621)) {
        CALL_OP_IMPL(bfloat16_t, long, 1);
    } else if (TILING_KEY_IS(622)) {
        CALL_OP_IMPL(bfloat16_t, long, 2);
    } else if (TILING_KEY_IS(623)) {
        CALL_OP_IMPL(bfloat16_t, long, 3);
    } else if (TILING_KEY_IS(624)) {
        CALL_OP_IMPL(bfloat16_t, long, 4);
    } else if (TILING_KEY_IS(625)) {
        CALL_OP_IMPL(bfloat16_t, long, 5);
    } else if (TILING_KEY_IS(626)) {
        CALL_OP_IMPL(bfloat16_t, long, 6);
    }
}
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
    DispatchFloatScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
    DispatchHalfScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
    DispatchIntScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
    DispatchUint8ScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
    DispatchInt8ScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
    DispatchBf16ScatterElements(var, indices, updates, tilingDevice, &pipe, workspace);
#endif
}

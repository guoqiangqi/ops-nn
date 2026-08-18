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
 * \file flat_quant.cpp
 * \brief
 */

#include "flat_quant_tiling_data.h"
#include "flat_quant_tiling_key.h"
#include "flat_quant_vec.h"
#include "flat_quant_cube.h"
#include "flat_quant_vec_one.h"
#include "flat_quant_cube_one.h"
#include "flat_quant_high.h"

using namespace FlatQuantNS;

#define INVOKE_FLAT_QUANT_IMPL(Ttype)                                                    \
    do {                                                                                 \
        if ASCEND_IS_AIV {                                                               \
            FlatQuantVecOne<Ttype> op;                                                   \
            op.Init(kronecker_p1, group_list, out, quant_scale, workspace, &tilingData); \
            op.Process();                                                                \
        }                                                                                \
        if ASCEND_IS_AIC {                                                               \
            FlatQuantCubeOne<Ttype> op;                                                  \
            op.Init(x, kronecker_p2, group_list, workspace, &tilingData);                \
            op.Process();                                                                \
        }                                                                                \
    } while (0)

template <int8_t VERSION, int8_t KERNEL_TYPE, int8_t OUT_DTYPE, int8_t SHAPE_MODE>
__global__ __aicore__ void flat_quant(GM_ADDR x, GM_ADDR kronecker_p1, GM_ADDR kronecker_p2, GM_ADDR group_list,
                                      GM_ADDR out, GM_ADDR quant_scale, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FlatQuantTilingData);
    GET_TILING_DATA(tilingData, tiling);
    const FlatQuantTilingData* __restrict tiling_data = &tilingData;
    const TCubeTiling* __restrict mmTilingR = &(tiling_data->matmulTilingR);
    const TCubeTiling* __restrict mmTilingL = &(tiling_data->matmulTilingL);

    GM_ADDR userWS = GetUserWorkspace(workspace);

    if constexpr (VERSION == FLAT_QUANT_ARCH22 && KERNEL_TYPE == FLAT_QUANT_KERNEL_BASIC &&
                  OUT_DTYPE == FLAT_QUANT_OUT_INT4 && SHAPE_MODE == FLAT_QUANT_SHAPE_DEFAULT) {
        if ASCEND_IS_AIV {
            FlatQuantVec<DTYPE_X, MM_BASE_MODE> op;
            op.Init(kronecker_p1, group_list, out, quant_scale, workspace, &tilingData);
            op.Process();
        }
        if ASCEND_IS_AIC {
            FlatQuantCube<DTYPE_X, MM_BASE_MODE> op;
            op.Init(x, kronecker_p1, kronecker_p2, group_list, workspace, &tilingData);
            op.Process();
        }
    } else if constexpr (VERSION == FLAT_QUANT_ARCH22 && KERNEL_TYPE == FLAT_QUANT_KERNEL_BASIC &&
                         OUT_DTYPE == FLAT_QUANT_OUT_INT4 && SHAPE_MODE == FLAT_QUANT_SHAPE_DOUBLE) {
        if ASCEND_IS_AIV {
            FlatQuantVec<DTYPE_X, MM_DOUBLE_MODE> op;
            op.Init(kronecker_p1, group_list, out, quant_scale, workspace, &tilingData);
            op.Process();
        }
        if ASCEND_IS_AIC {
            FlatQuantCube<DTYPE_X, MM_DOUBLE_MODE> op;
            op.Init(x, kronecker_p1, kronecker_p2, group_list, workspace, &tilingData);
            op.Process();
        }
    } else if constexpr (VERSION == FLAT_QUANT_ARCH22 && KERNEL_TYPE == FLAT_QUANT_KERNEL_BASIC &&
                         OUT_DTYPE == FLAT_QUANT_OUT_INT4 && SHAPE_MODE == FLAT_QUANT_SHAPE_SPLIT) {
        if ASCEND_IS_AIV {
            FlatQuantVec<DTYPE_X, MM_SPLIT_MODE> op;
            op.Init(kronecker_p1, group_list, out, quant_scale, workspace, &tilingData);
            op.Process();
        }
        if ASCEND_IS_AIC {
            FlatQuantCube<DTYPE_X, MM_SPLIT_MODE> op;
            op.Init(x, kronecker_p1, kronecker_p2, group_list, workspace, &tilingData);
            op.Process();
        }
    } else if constexpr (VERSION == FLAT_QUANT_ARCH22 && KERNEL_TYPE == FLAT_QUANT_KERNEL_HIGH_API &&
                         OUT_DTYPE == FLAT_QUANT_OUT_INT4 && SHAPE_MODE == FLAT_QUANT_SHAPE_DEFAULT) {
        FlatQuantHigh<DTYPE_X> op;
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.matmulR, mmTilingR, op.matmulL, mmTilingL);
        op.Init(x, kronecker_p1, kronecker_p2, group_list, out, quant_scale, workspace, &tilingData);
        op.Process();
    } else if constexpr (VERSION == FLAT_QUANT_ARCH22 && KERNEL_TYPE == FLAT_QUANT_KERNEL_BASIC &&
                         OUT_DTYPE == FLAT_QUANT_OUT_INT4 && SHAPE_MODE == FLAT_QUANT_SHAPE_ONE) {
        INVOKE_FLAT_QUANT_IMPL(DTYPE_X);
    }
}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flat_quant.cpp
 * \brief
 */
#include "../flat_quant_tiling_data.h"
#include "../flat_quant_tiling_key.h"
#include "flat_quant_high_v2.h"
#include "flat_quant_basic_cmct.h"
#include "../flat_quant_vec.h"
#include "../flat_quant_cube.h"
#include "../flat_quant_vec_one.h"
#include "../flat_quant_cube_one.h"
#include "../flat_quant_high.h"

using namespace FlatQuantNS;
using namespace Cmct;
using namespace Cmct::Gemm;

template <int8_t VERSION, int8_t KERNEL_TYPE, int8_t OUT_DTYPE, int8_t SHAPE_MODE>
__global__ __aicore__ void flat_quant(GM_ADDR x, GM_ADDR kronecker_p1, GM_ADDR kronecker_p2, GM_ADDR group_list,
                                      GM_ADDR out, GM_ADDR quant_scale, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(FlatQuantTilingData);
    GET_TILING_DATA(tilingData, tiling);
    const FlatQuantTilingData* __restrict tiling_data = &tilingData;
    const TCubeTiling* __restrict mmTilingR = &(tiling_data->matmulTilingR);
    const TCubeTiling* __restrict mmTilingL = &(tiling_data->matmulTilingL);
    if constexpr (std::is_same<DTYPE_OUT, fp4x2_e2m1_t>::value) {
        if constexpr (VERSION == FLAT_QUANT_ARCH35 && KERNEL_TYPE == FLAT_QUANT_KERNEL_HIGH_API &&
                      OUT_DTYPE == FLAT_QUANT_OUT_MXFP4 && SHAPE_MODE == FLAT_QUANT_SHAPE_DEFAULT) {
            FlatQuantHighV2<DTYPE_X> op;
            REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.matmulR, mmTilingR, op.matmulL, mmTilingL);
            op.Init(x, kronecker_p1, kronecker_p2, out, quant_scale, workspace, &tilingData);
            op.Process();
        } else if constexpr (VERSION == FLAT_QUANT_ARCH35 && KERNEL_TYPE == FLAT_QUANT_KERNEL_CMCT &&
                             OUT_DTYPE == FLAT_QUANT_OUT_MXFP4 && SHAPE_MODE == FLAT_QUANT_SHAPE_DEFAULT) {
            FlatQuantCmctKernel<DTYPE_X, DTYPE_OUT, DTYPE_QUANT_SCALE, layout::RowMajor>(
                x, kronecker_p1, kronecker_p2, out, quant_scale, workspace, tilingData);
        }
    } else {
        if constexpr (VERSION == FLAT_QUANT_ARCH35 && KERNEL_TYPE == FLAT_QUANT_KERNEL_HIGH_API &&
                      OUT_DTYPE == FLAT_QUANT_OUT_INT4 && SHAPE_MODE == FLAT_QUANT_SHAPE_DEFAULT) {
            FlatQuantHigh<DTYPE_X> op;
            REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.matmulR, mmTilingR, op.matmulL, mmTilingL);
            op.Init(x, kronecker_p1, kronecker_p2, group_list, out, quant_scale, workspace, &tilingData);
            op.Process();
        }
    }
}

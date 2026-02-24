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
 * \file mhc_sinkhorn_apt.cpp
 * \brief mhc_sinkhorn
 */ 
#include "arch35/mhc_sinkhorn.h"

using namespace AscendC;
using namespace MhcSinkhorn;

#define TILING_KEY_DATA_NUM_FLOAT32_TENSOR 1000000

extern "C" __global__ __aicore__ void mhc_sinkhorn(GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, 
                                            GM_ADDR sum_out, GM_ADDR workSpace, GM_ADDR tiling)
{
    GM_ADDR user = GetUserWorkspace(workSpace);
    if (user == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(MhcSinkhornTilingData);
    GET_TILING_DATA(tilingData, tiling);
    AscendC::TPipe pipe;
    if (TILING_KEY_IS(TILING_KEY_DATA_NUM_FLOAT32_TENSOR)) {
        SparseToDenseSimt<DTYPE_INDICES, DTYPE_Y, uint32_t, false> op(pipe, tilingData);
        op.Init(indices, output_shape, values, default_value, y);
        op.Process();
    } 
}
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
 * \file quantize.cpp
 * \brief Quantize kernel entry, ascend910b (DAV_2201) standard model.
 *
 * Per-binary dtypes come from compile-time macros DTYPE_X / DTYPE_SCALES / DTYPE_ZERO_POINTS / DTYPE_Y.
 * Mode is selected at runtime by the tiling key: KEY_PER_CHANNEL = 0, KEY_PER_TENSOR = 1.
 */

#include "quantize.h"

#define KEY_PER_CHANNEL 0
#define KEY_PER_TENSOR 1

using namespace AscendC;

extern "C" __global__ __aicore__ void quantize(GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y,
                                               GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    if (TILING_KEY_IS(KEY_PER_TENSOR)) {
        QuantizeOp::QuantizePerTensor<DTYPE_X, DTYPE_SCALES, DTYPE_ZERO_POINTS, DTYPE_Y> op;
        op.Init(x, scales, zero_points, y, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(KEY_PER_CHANNEL)) {
        QuantizeOp::QuantizePerChannel<DTYPE_X, DTYPE_SCALES, DTYPE_ZERO_POINTS, DTYPE_Y> op;
        op.Init(x, scales, zero_points, y, &tilingData);
        op.Process();
    }
}

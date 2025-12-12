/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad.cpp
 * \brief
 */

#include "log_softmax_grad_with_reduce.h"
#include "log_softmax_grad_no_reduce.h"

using namespace NsLogSoftmaxGrad;

template <uint32_t DIM1_MODE>
__global__ __aicore__ void log_softmax_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LogSoftmaxGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogSoftmaxGradTilingData, tilingData, tiling);

    TPipe pipe;
    if constexpr (DIM1_MODE == DIM1_GT_1) {
        LogSoftmaxGradWithReduce<DTYPE_INPUT_DY> op;
        op.Init(tilingData, &pipe);
        op.Process(x, y, z);
    } else if constexpr (DIM1_MODE == DIM1_EQ_1) {
        LogSoftmaxGradNoReduce<DTYPE_INPUT_DY> op;
        op.Init(tilingData, &pipe);
        op.Process(x, y, z);
    }
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/softplus_grad.h"

template <typename T>
__aicore__ inline void softplus_grad_kernel(GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput,
                                            GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(SoftplusGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftplusGradTilingData, tilingData, tiling);

    AscendC::TPipe pipe;

    KernelSoftplusGrad<T> op;
    op.Init(&pipe, gradOutput, inputFeatures, gradInput, workspace, tilingData);
    op.Process();
}

extern "C" __global__ __aicore__ void softplus_grad(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                                    GM_ADDR workspace, GM_ADDR tiling) {
    #ifndef DTYPE_GRADIENTS
        #define DTYPE_GRADIENTS half
    #endif

    softplus_grad_kernel<DTYPE_GRADIENTS>(gradients, features, backprops, workspace, tiling);
}

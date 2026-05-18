/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "radix_top_k_struct.h"
#include "radix_top_k_tiling_key.h"
// #include "radix_top_k.h"
#include "radix_top_k_perf.h"
// #include "radix_top_k_test.h"

template <bool sorted, bool largest>
__global__ __aicore__ void radix_top_k(
    GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::TPipe tpipe;
    REGISTER_TILING_DEFAULT(RadixTopKTilingData);
    GET_TILING_DATA(tilingData, tiling);
#if (defined(DTYPE_X))
    RadixTopK::RadixTopKLarge<DTYPE_X, largest> op(tpipe, tilingData);
    op.Init(x, k, values, indices, workspace);
    op.Process();
#endif
}
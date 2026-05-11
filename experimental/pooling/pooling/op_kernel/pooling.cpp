/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include "pooling.h"
#include "pooling_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void pooling(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PoolingTilingData);
    GET_TILING_DATA_WITH_STRUCT(PoolingTilingData, tilingData, tiling);

    AscendC::TPipe pipe;
    if constexpr (schMode == POOLING_TPL_SCH_MODE_FP16) {
        NsPooling::KernelPooling<half> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
    }
    if constexpr (schMode == POOLING_TPL_SCH_MODE_FP32) {
        NsPooling::KernelPooling<float> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
    }
    if constexpr (schMode == POOLING_TPL_SCH_MODE_INT8) {
        NsPooling::KernelPooling<int8_t> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
    }
}

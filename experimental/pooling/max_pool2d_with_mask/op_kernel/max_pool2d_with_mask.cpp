/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "max_pool2d_with_mask.h"

template <uint32_t schMode>
__global__ __aicore__ void max_pool2d_with_mask(GM_ADDR self, GM_ADDR out, GM_ADDR indices, GM_ADDR workspace,
                                                GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaxPool2dWithMaskTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaxPool2dWithMaskTilingData, tilingData, tiling);

    if constexpr (schMode == MAXPOOL2DMASK_TPL_SCH_MODE_FP16) {
        NsMaxPool2dWithMask::MaxPool2dWithMask<half> op;
        op.Init(self, out, indices, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == MAXPOOL2DMASK_TPL_SCH_MODE_FP32) {
        NsMaxPool2dWithMask::MaxPool2dWithMask<float> op;
        op.Init(self, out, indices, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == MAXPOOL2DMASK_TPL_SCH_MODE_BF16) {
        NsMaxPool2dWithMask::MaxPool2dWithMask<bfloat16_t> op;
        op.Init(self, out, indices, workspace, &tilingData);
        op.Process();
    }
}

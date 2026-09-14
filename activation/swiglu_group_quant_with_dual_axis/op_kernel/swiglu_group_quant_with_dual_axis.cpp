/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "arch35/swiglu_group_quant_with_dual_axis_legacy_tiling_compat.h"
#include "arch35/swiglu_group_quant_with_dual_axis_kernel.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void swiglu_group_quant_with_dual_axis(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex,
                                                                         GM_ADDR scale, GM_ADDR y1,
                                                                         GM_ADDR mxScale1, GM_ADDR y2,
                                                                         GM_ADDR mxScale2, GM_ADDR yOrigin,
                                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    (void)scale;
    (void)workspace;
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantWithDualAxisTilingData, tilingData, tiling);
    if (tilingData.version != 2) {
        return;
    }

    const int64_t originalOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    TPipe pipe;
    if (TILING_KEY_IS(5)) {
        if ((tilingData.flags & SwigluGroupQuantWithDualAxisKernel::kOutputOriginFlag) != 0) {
            SwigluGroupQuantWithDualAxisKernel::SwigluGroupQuantWithDualAxis<DTYPE_X, true> op;
            op.Init(x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin, &tilingData, &pipe);
            op.Process();
        } else {
            SwigluGroupQuantWithDualAxisKernel::SwigluGroupQuantWithDualAxis<DTYPE_X, false> op;
            op.Init(x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin, &tilingData, &pipe);
            op.Process();
        }
    }
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(originalOverflowMode);
}

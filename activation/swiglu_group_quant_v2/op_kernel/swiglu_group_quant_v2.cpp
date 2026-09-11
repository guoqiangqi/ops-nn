/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define SWIGLU_GROUP_QUANT_V2_COMPILE
#include "../swiglu_group_quant/arch35/swiglu_group_quant_v2_policy.h"
#include "../swiglu_group_quant/arch35/swiglu_mx_quant_perf.h"
#include "../swiglu_group_quant/arch35/swiglu_group_quant_v2_dual.h"
#undef SWIGLU_GROUP_QUANT_V2_COMPILE

using namespace AscendC;

extern "C" __global__ __aicore__ void swiglu_group_quant_v2(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex,
                                                            GM_ADDR scale, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2,
                                                            GM_ADDR mxScale2, GM_ADDR yOrigin, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    (void)scale;
    (void)yOrigin;
    (void)workspace;
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantV2TilingData, tilingData, tiling);
    if (tilingData.version != 2) {
        return;
    }

    const int64_t originalOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    TPipe pipe;
    if (TILING_KEY_IS(1)) {
        using Policy = SwigluGroupQuant::V2MxPolicy<DTYPE_X, fp8_e4m3fn_t, uint8_t, false>;
        SwigluGroupQuant::SwigluMxQuantPerf<DTYPE_X, fp8_e4m3fn_t, uint8_t, false, Policy> op;
        op.Init(x, weight, groupIndex, y1, mxScale1, nullptr, nullptr, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(5)) {
        SwigluGroupQuantV2Kernel::DualAxisV2<DTYPE_X> op;
        op.Init(x, weight, groupIndex, y1, mxScale1, y2, mxScale2, &tilingData, &pipe);
        op.Process();
    }
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(originalOverflowMode);
}

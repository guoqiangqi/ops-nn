/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0.
 */

#include "swiglu_group_quant_grad_with_dual_axis_regbase.h"
#include "swiglu_group_quant_grad_with_dual_axis_tilingdata.h"
#include "swiglu_group_quant_grad_with_dual_axis_tiling_key.h"

using namespace SwigluGroupQuantGradWithDualAxisOp;

#if (__NPU_ARCH__ == 3510)
#define SAVE_MX_OVERFLOW_MODE() \
    int64_t overflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>()
#define RESTORE_MX_OVERFLOW_MODE() \
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(overflowMode)
#else
#define SAVE_MX_OVERFLOW_MODE()
#define RESTORE_MX_OVERFLOW_MODE()
#endif

#define INVOKE_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS(hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit) \
    do {                                                                                                  \
        SAVE_MX_OVERFLOW_MODE();                                                                          \
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantGradWithDualAxisMxTilingData, tilingData, tiling);    \
        AscendC::TPipe pipe;                                                                               \
        SwigluGroupQuantGradWithDualAxisMx::SwigluGroupQuantGradWithDualAxisMxBase<                       \
            DTYPE_X, DTYPE_Y1, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit> op(&tilingData, &pipe); \
        op.Init(x, gradY, weight, yOrigin, groupIndex, nullptr, gradWeight,                                \
                y1, mxScale1, y2, mxScale2);                                                              \
        op.Process();                                                                                      \
        RESTORE_MX_OVERFLOW_MODE();                                                                        \
    } while (0)

template <uint64_t quantMode = TPL_MX_MODE, uint64_t hasGroupIndex = TPL_NO_GROUP_INDEX,
          uint64_t hasWeight = TPL_NO_WEIGHT, uint64_t hasYOrigin = TPL_NO_Y_ORIGIN,
          uint64_t hasClampLimit = TPL_NO_CLAMP>
__global__ __aicore__ void swiglu_group_quant_grad_with_dual_axis(
    GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex,
    GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2, GM_ADDR gradWeight,
    GM_ADDR workspace, GM_ADDR tiling)
{
    static_assert(quantMode == TPL_MX_MODE, "only MX mode is supported");
    REGISTER_TILING_DEFAULT(SwigluGroupQuantGradWithDualAxisMxTilingData);
    INVOKE_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS(
        hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit);
}

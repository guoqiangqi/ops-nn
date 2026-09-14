/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include "swiglu_group_quant_grad.h"
#include "swiglu_group_dual_quant_backward_regbase.h"
#include "swiglu_group_dual_quant_backward_tilingdata.h"
#include "swiglu_group_quant_grad_tiling_key.h"

using namespace SwigluGroupQuantGradOp;

template <uint64_t isGroupIdx, uint64_t isWeight>
__aicore__ inline void RunMx(
    GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
    GM_ADDR gradWeight, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantGradMxTilingData, tilingData, tiling);
#if (__NPU_ARCH__ == 3510)
    int64_t overflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif
    AscendC::TPipe pipe;
    SwigluGroupQuantGradMx::SwigluGroupQuantGradMxBase<DTYPE_X, DTYPE_Y1, isGroupIdx, isWeight> op(
        &tilingData, &pipe);
    op.Init(x, gradY, weight, yOrigin, groupIndex, gradX, gradWeight, y1, mxScale1, y2, mxScale2);
    op.Process();
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(overflowMode);
#endif
}

#define INVOKE_SWIGLU_GROUP_QUANT_GRAD_LEGACY()                                               \
    do {                                                                                      \
        SwigluGroupQuantGrad<DTYPE_X> op;                                                     \
        op.Init(gradY, x, weight, yOrigin, groupIndex, gradX, gradWeight, workspace, tiling); \
        op.Process();                                                                         \
    } while (0)

#if ORIG_DTYPE_X != DT_FLOAT
#define INVOKE_SWIGLU_GROUP_DUAL_QUANT_BACKWARD(isGroupIdx, isWeight)                         \
    do {                                                                                      \
        RunMx<isGroupIdx, isWeight>(gradY, x, weight, yOrigin, groupIndex, gradX, gradWeight, \
                                    y1, mxScale1, y2, mxScale2, tiling);                       \
    } while (0)
#else
// MX mode only supports float16/bfloat16. Host tiling never selects an MX key for float kernels.
#define INVOKE_SWIGLU_GROUP_DUAL_QUANT_BACKWARD(isGroupIdx, isWeight) do { } while (0)
#endif

template <uint64_t quantMode = TPL_LEGACY_MODE, uint64_t isGroupIdx = TPL_NO_GROUP_INDEX,
          uint64_t isWeight = TPL_NO_WEIGHT>
__global__ __aicore__ void swiglu_group_quant_grad(
    GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
    GM_ADDR gradWeight, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2, GM_ADDR workspace,
    GM_ADDR tiling)
{
    if constexpr (quantMode == TPL_LEGACY_MODE) {
        INVOKE_SWIGLU_GROUP_QUANT_GRAD_LEGACY();
    } else if constexpr (quantMode == TPL_MX_MODE) {
        INVOKE_SWIGLU_GROUP_DUAL_QUANT_BACKWARD(isGroupIdx, isWeight);
    }
}

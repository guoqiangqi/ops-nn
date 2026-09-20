/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_quant_with_dual_axis.cpp
 * \brief Kernel entry of SwigluGroupQuantWithDualAxis.
 */

#include "arch35/swiglu_group_quant_with_dual_axis_kernel.h"
#include "arch35/swiglu_group_quant_mx_kernel.h"

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace AscendC;

namespace {
__aicore__ inline SwigluGroupQuantMxTilingData MakeMxTilingData(
    const SwigluGroupQuantWithDualAxisTilingData& tilingData)
{
    constexpr int64_t tileCols = SwigluGroupQuantMx::ONCE_ROW_LEN;
    SwigluGroupQuantMxTilingData mxTilingData = {};
    mxTilingData.usedCoreNum = tilingData.usedCoreCount;
    mxTilingData.activateLeft = 1;
    mxTilingData.dimM = tilingData.t;
    mxTilingData.dimN = tilingData.h;
    mxTilingData.numGroups = (tilingData.flags & (1U << 1)) != 0 ? tilingData.groupCount : 1;
    mxTilingData.dimNBlockNum = (tilingData.h + tileCols - 1) / tileCols;
    mxTilingData.dimNTail = tilingData.h % tileCols == 0 ? tileCols : tilingData.h % tileCols;
    return mxTilingData;
}

template <uint64_t mode, uint64_t isGroupIdx, bool hasAttrs, bool hasClamp>
__aicore__ inline void RunMxQuant(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y1,
                                  GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2, GM_ADDR yOrigin,
                                  SwigluGroupQuantMxTilingData* tilingData,
                                  const SwigluGroupQuantWithDualAxisTilingData& groupTiling, TPipe* pipe)
{
    SwigluGroupQuantMx::SwigluGroupQuantMxKernel<
        DTYPE_X, DTYPE_Y1, mode, AscendC::RoundMode::CAST_RINT, TPL_SCALE_ALG_1, isGroupIdx, hasAttrs,
        hasClamp, SwigluGroupQuantMx::DualAxisPolicy>
        op(tilingData, pipe, groupTiling.clampLimit, groupTiling.alpha, groupTiling.bias,
           groupTiling.flags, groupTiling.weightType);
    op.Init(x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin);
    op.Process();
}

template <uint64_t mode, uint64_t isGroupIdx>
__aicore__ inline void DispatchMxQuant(
    GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2,
    GM_ADDR yOrigin, SwigluGroupQuantMxTilingData* tilingData,
    const SwigluGroupQuantWithDualAxisTilingData& groupTiling, TPipe* pipe)
{
    const bool hasClamp = groupTiling.clampLimit > 0.0F;
    const bool hasAttrs = hasClamp || groupTiling.alpha != 1.0F || groupTiling.bias != 0.0F;
    if (!hasAttrs) {
        RunMxQuant<mode, isGroupIdx, false, false>(x, weight, groupIndex, y1, mxScale1, y2, mxScale2,
                                                   yOrigin, tilingData, groupTiling, pipe);
    } else if (hasClamp) {
        RunMxQuant<mode, isGroupIdx, true, true>(x, weight, groupIndex, y1, mxScale1, y2, mxScale2,
                                                 yOrigin, tilingData, groupTiling, pipe);
    } else {
        RunMxQuant<mode, isGroupIdx, true, false>(x, weight, groupIndex, y1, mxScale1, y2, mxScale2,
                                                  yOrigin, tilingData, groupTiling, pipe);
    }
}
} // namespace

extern "C" __global__ __aicore__ void swiglu_group_quant_with_dual_axis(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex,
                                                                        GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2,
                                                                        GM_ADDR mxScale2, GM_ADDR yOrigin,
                                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantWithDualAxisTilingData, tilingData, tiling);
    if (tilingData.version != 2) {
        return;
    }

    const int64_t originalOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    TPipe pipe;
    if (TILING_KEY_IS(3)) {
        auto mxTilingData = MakeMxTilingData(tilingData);
        const bool hasGroup = (tilingData.flags & (1U << 1)) != 0;
        if (mxTilingData.dimNBlockNum < mxTilingData.usedCoreNum) {
            if (hasGroup) {
                DispatchMxQuant<TPL_MODE_ROTATE, TPL_GROUP_INDEX>(
                    x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin,
                    &mxTilingData, tilingData, &pipe);
            } else {
                DispatchMxQuant<TPL_MODE_ROTATE, TPL_NO_GROUP_INDEX>(
                    x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin,
                    &mxTilingData, tilingData, &pipe);
            }
        } else {
            if (hasGroup) {
                DispatchMxQuant<TPL_MODE_BLOCK, TPL_GROUP_INDEX>(
                    x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin,
                    &mxTilingData, tilingData, &pipe);
            } else {
                DispatchMxQuant<TPL_MODE_BLOCK, TPL_NO_GROUP_INDEX>(
                    x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin,
                    &mxTilingData, tilingData, &pipe);
            }
        }
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(originalOverflowMode);
        return;
    }
    if (TILING_KEY_IS(1)) {
        SwigluGroupQuantWithDualAxisKernel::SwigluGroupQuantWithDualAxis<DTYPE_X, DTYPE_Y1, false> op;
        op.Init(x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        SwigluGroupQuantWithDualAxisKernel::SwigluGroupQuantWithDualAxis<DTYPE_X, DTYPE_Y1, true> op;
        op.Init(x, weight, groupIndex, y1, mxScale1, y2, mxScale2, yOrigin, &tilingData, &pipe);
        op.Process();
    }
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(originalOverflowMode);
}

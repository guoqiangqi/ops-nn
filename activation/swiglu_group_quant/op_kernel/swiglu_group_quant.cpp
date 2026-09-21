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
 * \file swiglu_group_quant.cpp
 * \brief
 */

#include "arch35/swiglu_group_quant_tiling_data.h"
#include "arch35/swiglu_group_quant_tiling_key.h"
#include "arch35/swiglu_group_quant_perf.h"
#include "arch35/swiglu_mx_quant_perf.h"
#include "arch35/swiglu_mxfp4_quant_perf.h"
#include "arch35/swiglu_dynamic_group_quant_hifp8.h"
#include "arch35/swiglu_static_group_quant_hifp8.h"
#include "../swiglu_group_quant_with_dual_axis/arch35/swiglu_group_quant_mx_kernel.h"
#define BLOCK_QUANT_TILING_KEY 1000
#define BLOCK_QUANT_YORIGIN_TILING_KEY 1100
#define MX_QUANT_TILING_KEY 2000
#define MX_QUANT_YORIGIN_TILING_KEY 2100
#define MXFP4_QUANT_TILING_KEY 3000
#define MXFP4_QUANT_YORIGIN_TILING_KEY 3100
#define DYNAMIC_HIFP8_QUANT_TILING_KEY 4000
#define STATIC_HIFP8_QUANT_TILING_KEY 4100
#define MX_QUANT_EXTEND_TILING_KEY 5000
#define MX_QUANT_EXTEND_YORIGIN_TILING_KEY 5100
using namespace AscendC;

template <typename T0, typename T1, typename T2, bool outputOrigin>
__aicore__ inline void RunMxQuant(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR yScale,
                                  GM_ADDR yOrigin, GM_ADDR userWs, const SwigluGroupQuantTilingData* tilingData,
                                  TPipe* pipe)
{
    SwigluGroupQuant::SwigluMxQuantPerf<T0, T1, T2, outputOrigin> op;
    op.Init(x, weight, groupIndex, y, yScale, yOrigin, userWs, tilingData, pipe);
    op.Process();
}

__aicore__ inline SwigluGroupQuantMxTilingData MakeMxQuantExtendTiling(
    const SwigluGroupQuantMxExtendTilingData& tilingData)
{
    SwigluGroupQuantMxTilingData sharedTiling = {};
    sharedTiling.usedCoreNum = tilingData.usedCoreNum;
    sharedTiling.activateLeft = 1;
    sharedTiling.dimM = tilingData.dimM;
    sharedTiling.dimN = tilingData.dimN;
    sharedTiling.numGroups = 1;
    sharedTiling.dimNBlockNum = tilingData.dimNBlockNum;
    sharedTiling.dimNTail = tilingData.dimNTail;
    return sharedTiling;
}

template <typename xDtype, typename yDtype, uint64_t mode, bool hasAttrs, bool hasClamp>
__aicore__ inline void RunMxQuantExtendShared(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR yScale,
                                              GM_ADDR yOrigin, SwigluGroupQuantMxTilingData* sharedTiling,
                                              const SwigluGroupQuantMxExtendTilingData& tilingData, TPipe* pipe)
{
    SwigluGroupQuantMx::SwigluGroupQuantMxKernel<xDtype, yDtype, mode, AscendC::RoundMode::CAST_RINT, TPL_SCALE_ALG_1,
                                                 TPL_NO_GROUP_INDEX, hasAttrs, hasClamp,
                                                 SwigluGroupQuantMx::SingleAxisPolicy>
        op(sharedTiling, pipe, tilingData.clampLimit, tilingData.alpha, tilingData.bias, tilingData.flags,
           tilingData.weightType);
    op.Init(x, weight, groupIndex, y, yScale, nullptr, nullptr, yOrigin);
    op.Process();
}

template <typename xDtype, typename yDtype, uint64_t mode>
__aicore__ inline void DispatchMxQuantExtendShared(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y,
                                                   GM_ADDR yScale, GM_ADDR yOrigin,
                                                   SwigluGroupQuantMxTilingData* sharedTiling,
                                                   const SwigluGroupQuantMxExtendTilingData& tilingData, TPipe* pipe)
{
    const bool hasClamp = (tilingData.flags & MX_HAS_CLAMP) != 0;
    const bool hasAttrs = hasClamp || tilingData.alpha != 1.0F || tilingData.bias != 0.0F;
    if (!hasAttrs) {
        RunMxQuantExtendShared<xDtype, yDtype, mode, false, false>(x, weight, groupIndex, y, yScale, yOrigin,
                                                                   sharedTiling, tilingData, pipe);
    } else if (hasClamp) {
        RunMxQuantExtendShared<xDtype, yDtype, mode, true, true>(x, weight, groupIndex, y, yScale, yOrigin,
                                                                 sharedTiling, tilingData, pipe);
    } else {
        RunMxQuantExtendShared<xDtype, yDtype, mode, true, false>(x, weight, groupIndex, y, yScale, yOrigin,
                                                                  sharedTiling, tilingData, pipe);
    }
}

template <typename xDtype, typename yDtype>
__aicore__ inline void RunMxQuantExtend(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR yScale,
                                        GM_ADDR yOrigin, const SwigluGroupQuantMxExtendTilingData& tilingData,
                                        TPipe* pipe)
{
    constexpr bool supportedX = IsSameType<xDtype, half>::value || IsSameType<xDtype, bfloat16_t>::value;
    constexpr bool supportedY = IsSameType<yDtype, fp8_e4m3fn_t>::value || IsSameType<yDtype, fp8_e5m2_t>::value;
    if constexpr (supportedX && supportedY) {
        auto sharedTiling = MakeMxQuantExtendTiling(tilingData);
        if (sharedTiling.dimNBlockNum < sharedTiling.usedCoreNum) {
            DispatchMxQuantExtendShared<xDtype, yDtype, TPL_MODE_ROTATE>(x, weight, groupIndex, y, yScale, yOrigin,
                                                                         &sharedTiling, tilingData, pipe);
        } else {
            DispatchMxQuantExtendShared<xDtype, yDtype, TPL_MODE_BLOCK>(x, weight, groupIndex, y, yScale, yOrigin,
                                                                        &sharedTiling, tilingData, pipe);
        }
    }
}

template <uint64_t KERNEL_MODE>
__global__ __aicore__ void swiglu_group_quant(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR scale, GM_ADDR y,
                                              GM_ADDR yScale, GM_ADDR yOrigin, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SwigluGroupQuantTilingData);
    if (workspace == nullptr) {
        return;
    }

    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }
    TPipe pipe;
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    if constexpr (KERNEL_MODE == BLOCK_QUANT_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantTilingData, tilingData, tiling);
        SwigluGroupQuant::SwigluGroupQuantPerf<DTYPE_X, DTYPE_Y, DTYPE_Y_SCALE, false> op;
        op.Init(x, weight, groupIndex, y, yScale, yOrigin, userWs, &tilingData, &pipe);
        op.Process();
    } else if constexpr (KERNEL_MODE == BLOCK_QUANT_YORIGIN_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantTilingData, tilingData, tiling);
        SwigluGroupQuant::SwigluGroupQuantPerf<DTYPE_X, DTYPE_Y, DTYPE_Y_SCALE, true> op;
        op.Init(x, weight, groupIndex, y, yScale, yOrigin, userWs, &tilingData, &pipe);
        op.Process();
    } else if constexpr (KERNEL_MODE == MX_QUANT_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantTilingData, tilingData, tiling);
        RunMxQuant<DTYPE_X, DTYPE_Y, DTYPE_Y_SCALE, false>(x, weight, groupIndex, y, yScale, yOrigin, userWs,
                                                           &tilingData, &pipe);
    } else if constexpr (KERNEL_MODE == MX_QUANT_YORIGIN_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantTilingData, tilingData, tiling);
        RunMxQuant<DTYPE_X, DTYPE_Y, DTYPE_Y_SCALE, true>(x, weight, groupIndex, y, yScale, yOrigin, userWs,
                                                          &tilingData, &pipe);
    } else if constexpr (KERNEL_MODE == MXFP4_QUANT_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantTilingData, tilingData, tiling);
        SwigluGroupQuant::SwigluMxFp4QuantPerf<DTYPE_X, DTYPE_Y, DTYPE_Y_SCALE, false> op;
        op.Init(x, weight, groupIndex, y, yScale, yOrigin, userWs, &tilingData, &pipe);
        op.Process();
    } else if constexpr (KERNEL_MODE == MXFP4_QUANT_YORIGIN_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantTilingData, tilingData, tiling);
        SwigluGroupQuant::SwigluMxFp4QuantPerf<DTYPE_X, DTYPE_Y, DTYPE_Y_SCALE, true> op;
        op.Init(x, weight, groupIndex, y, yScale, yOrigin, userWs, &tilingData, &pipe);
        op.Process();
    } else if constexpr (KERNEL_MODE == MX_QUANT_EXTEND_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantMxExtendTilingData, tilingData, tiling);
        RunMxQuantExtend<DTYPE_X, DTYPE_Y>(x, weight, groupIndex, y, yScale, yOrigin, tilingData, &pipe);
    } else if constexpr (KERNEL_MODE == MX_QUANT_EXTEND_YORIGIN_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantMxExtendTilingData, tilingData, tiling);
        RunMxQuantExtend<DTYPE_X, DTYPE_Y>(x, weight, groupIndex, y, yScale, yOrigin, tilingData, &pipe);
    } else if constexpr (KERNEL_MODE == DYNAMIC_HIFP8_QUANT_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantHifp8TilingData, hifp8TilingData, tiling);
        SwigluGroupQuantDynamicHifp8Ops::SwigluGroupQuantDynamicHifp8Kernel<DTYPE_X> op;
        op.Init(x, weight, groupIndex, y, yScale, yOrigin, userWs, &hifp8TilingData, &pipe);
        op.Process();
    } else if constexpr (KERNEL_MODE == STATIC_HIFP8_QUANT_TILING_KEY) {
        GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantHifp8TilingData, hifp8TilingData, tiling);
        SwigluGroupQuantStaticHifp8Ops::SwigluGroupQuantStaticHifp8Kernel<DTYPE_X> op;
        op.Init(x, weight, groupIndex, scale, y, yOrigin, userWs, &hifp8TilingData, &pipe);
        op.Process();
    }
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
}

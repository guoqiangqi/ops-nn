/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "max_pool3_d.h"
#include "max_pool3_d_exact.h"
#include "max_pool3_d_tiling_key.h"

template <typename Kernel>
__aicore__ inline void RunNoTilingKernel(GM_ADDR x, GM_ADDR y)
{
    Kernel op;
    op.Init(x, y);
    op.Process();
}

template <uint32_t schMode>
__aicore__ inline void RunDefaultWithTiling(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
    MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
    op.Init(x, y, &tilingData);
    op.Process();
}

template <uint32_t schMode>
__aicore__ inline void RunTinyK3Mode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
    if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
        if (tilingData.inputC0Block == 16 && tilingData.inputC1 == 1) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DTinyK3FloatPhysicalExactKernel<DTYPE_X, true>>(x, y);
        } else {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DTinyK3FloatPhysicalExactKernel<DTYPE_X>>(x, y);
        }
    } else {
        MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
        op.InitTinyK3Dedicated(x, y, &tilingData);
        op.ProcessTinyK3Dedicated();
    }
}

template <uint32_t schMode>
__aicore__ inline void RunK1WideMode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
        MaxPool3DExp::MaxPool3DK1WideExactKernel<DTYPE_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
        RunNoTilingKernel<MaxPool3DExp::MaxPool3DK1WideHalfPhysicalExactKernel<DTYPE_X>>(x, y);
    }
}

template <uint32_t schMode>
__aicore__ inline void RunK1SmallLogicalMode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
        RunNoTilingKernel<MaxPool3DExp::MaxPool3DK1SmallPhysicalExactKernel<DTYPE_X, true>>(x, y);
    } else if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
        if (tilingData.dataFormat == MaxPool3DExp::FORMAT_NCDHW_VALUE) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DK1SmallFloatNcdhwExactKernel<DTYPE_X>>(x, y);
        } else {
            MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
            op.InitNdhwcK1SmallDedicated(x, y, &tilingData);
            op.ProcessNdhwcK1SmallDedicated();
        }
    }
}

template <uint32_t schMode>
__aicore__ inline void RunHOnlyMode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
        RunNoTilingKernel<MaxPool3DExp::MaxPool3DHOnlyHalfPhysicalExactKernel<DTYPE_X>>(x, y);
    } else if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
        MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
        op.InitHOnlyStride3Dedicated(x, y, &tilingData);
        op.ProcessHOnlyStride3Dedicated();
    }
}

template <uint32_t schMode>
__aicore__ inline void RunNonCovidStride2Mode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
    if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
        if (tilingData.inputC0Block == 16 && tilingData.inputC1 == 2) {
            op.template InitPool2Stride2NonCovidDedicated<true>(x, y);
            op.template ProcessPool2Stride2NonCovidDedicated<true>();
        } else {
            op.InitPool2Stride2NonCovidDedicated(x, y);
            op.ProcessPool2Stride2NonCovidDedicated();
        }
    } else if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
        op.InitPool2Stride2NonCovidDedicated(x, y);
        op.template ProcessPool2Stride2NonCovidDedicated<false, true>();
    }
}

template <uint32_t schMode>
__aicore__ inline void RunD3W3Mode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
        if (tilingData.inputC0Block == 16 && tilingData.inputC1 == 1) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DD3W3FloatPhysicalExactKernel<DTYPE_X, true>>(x, y);
        } else {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DD3W3FloatPhysicalExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
        RunNoTilingKernel<MaxPool3DExp::MaxPool3DD3W3HalfPhysicalExactKernel<DTYPE_X>>(x, y);
    }
}

template <uint32_t schMode>
__aicore__ inline void RunLowScheduleMode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_TINY_K3) {
        RunTinyK3Mode<schMode>(x, y, tiling);
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NCDHW_D4_STRIDE2) {
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
        MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
        op.InitNcdhwD4Stride2Dedicated(x, y, &tilingData);
        op.ProcessNcdhwD4Stride2Dedicated();
    } else {
        RunDefaultWithTiling<schMode>(x, y, tiling);
    }
}

template <uint32_t schMode>
__aicore__ inline void RunMiddleScheduleMode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_DILATED_W_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value || AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DDilatedWExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_K1_WIDE_EXACT) {
        RunK1WideMode<schMode>(x, y, tiling);
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NDHWC_COVID006_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
            op.InitPool2Stride2PhysicalCovid006Dedicated(x, y);
            op.ProcessPool2Stride2PhysicalCovid006Pipeline();
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_K1_SMALL_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DK1SmallPhysicalExactKernel<DTYPE_X>>(x, y);
        } else if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DK1SmallFloatPhysicalExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_H_ONLY_EXACT) {
        RunHOnlyMode<schMode>(x, y, tiling);
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NONCOVID_STRIDE2_EXACT) {
        RunNonCovidStride2Mode<schMode>(x, y, tiling);
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_D3W3_EXACT) {
        RunD3W3Mode<schMode>(x, y, tiling);
    }
}

template <uint32_t schMode>
__aicore__ inline void RunHighScheduleMode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_COVID_SMALL_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DCovidSmallFloatPhysicalExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_TINY_K3_HALF_N_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DTinyK3HalfWholeNExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_COVID_HALF_C128_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DCovidC128HalfExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_COVID_C64_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DCovidSmallFloatPhysicalExactKernel<DTYPE_X, true>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_K1_SMALL_LOGICAL_EXACT) {
        RunK1SmallLogicalMode<schMode>(x, y, tiling);
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_D3H3_PHYSICAL_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value || AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunDefaultWithTiling<schMode>(x, y, tiling);
        }
    }
}

template <uint32_t schMode>
__aicore__ inline void RunLatestScheduleMode(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_D2H3W2_PHYSICAL_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DD2H3W2HalfPhysicalExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NCDHW_COVID_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            GET_TILING_DATA_WITH_STRUCT(MaxPool3DTilingData, tilingData, tiling);
            MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
            op.InitNcdhwCovidDedicated(x, y, &tilingData);
            op.ProcessNcdhwCovidDedicated();
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_K1_WIDE_FLOAT_PHYSICAL_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DK1WideFloatPhysicalExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_H_ONLY_HALF_NDHWC_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DHOnlyHalfNdhwcExactKernel<DTYPE_X>>(x, y);
        } else if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DHOnlyFloatPhysicalExactKernel<DTYPE_X>>(x, y);
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NONCOVID_STRIDE2_HALF_NDHWC_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, half>::value) {
            MaxPool3DExp::MaxPool3DKernel<DTYPE_X, schMode> op;
            op.InitPool2Stride2NonCovidDedicated(x, y);
            op.template ProcessPool2Stride2NonCovidDedicated<false, true>();
        }
    } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_DILATED_W_FLOAT_NCDHW_EXACT) {
        if constexpr (AscendC::Std::is_same<DTYPE_X, float>::value) {
            RunNoTilingKernel<MaxPool3DExp::MaxPool3DDilatedWFloatNcdhwExactKernel<DTYPE_X>>(x, y);
        }
    }
}

template <uint32_t schMode>
__global__ __aicore__ void max_pool3_d(GM_ADDR x, GM_ADDR y, [[maybe_unused]] GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MaxPool3DTilingData);
    if constexpr (schMode <= MAX_POOL3_D_TPL_SCH_MODE_NCDHW_D4_STRIDE2) {
        RunLowScheduleMode<schMode>(x, y, tiling);
    } else if constexpr (schMode <= MAX_POOL3_D_TPL_SCH_MODE_D3W3_EXACT) {
        RunMiddleScheduleMode<schMode>(x, y, tiling);
    } else if constexpr (schMode <= MAX_POOL3_D_TPL_SCH_MODE_D3H3_PHYSICAL_EXACT) {
        RunHighScheduleMode<schMode>(x, y, tiling);
    } else {
        RunLatestScheduleMode<schMode>(x, y, tiling);
    }
}

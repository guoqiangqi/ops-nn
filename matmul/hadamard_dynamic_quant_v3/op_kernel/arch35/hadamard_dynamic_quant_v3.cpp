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
 * \file hadamard_dynamic_quant_v3.cpp
 * \brief Unified kernel entry point for HadamardDynamicQuantV3 operator
 */

#include "kernel_operator.h"
#include "hadamard_dynamic_quant_v3_basic_cmct.h"

using namespace AscendC;
using namespace HadamardDynamicQuantV3NS;
using namespace Cmct;
using namespace Cmct::Gemm;
using HadamardDynamicQuantV3Opt::HadamardDynamicQuantV3TilingData;

extern "C" __global__ __aicore__ void hadamard_dynamic_quant_v3(GM_ADDR x, GM_ADDR signH, GM_ADDR y, GM_ADDR scale,
                                                                 GM_ADDR workSpace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(HadamardDynamicQuantV3TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(HadamardDynamicQuantV3TilingData, tilingData, tiling);

    if (tilingData.isSignHNz != 0) {
        // NZ数据在GM中的排布与L1的Nz分形布局一致，直接以Nz layout做GM->L1拷贝
        HadamardDynamicQuantV3CmctKernel<DTYPE_X, DTYPE_Y, DTYPE_SCALE, layout::Nz>(x, signH, y, scale, workSpace,
                                                                                    tilingData);
    } else {
        HadamardDynamicQuantV3CmctKernel<DTYPE_X, DTYPE_Y, DTYPE_SCALE, layout::RowMajor>(x, signH, y, scale,
                                                                                          workSpace, tilingData);
    }
}

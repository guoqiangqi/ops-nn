/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rotate_quant.cpp
 * \brief Unified kernel entry point for RotateQuant operator
 */

#include "kernel_operator.h"
#include "rotate_quant.h"

using namespace AscendC;
using namespace RotateQuantOpt;

#ifdef __CCE_KT_TEST__
#define KERNEL_LINKAGE static
#else
#define KERNEL_LINKAGE extern "C"
#endif

constexpr uint32_t AIC_CORE_NUM = 24;
constexpr uint32_t AIV_CORE_NUM = 48;

KERNEL_LINKAGE __global__ __aicore__ void rotate_quant(
    GM_ADDR x,
    GM_ADDR rot,
    GM_ADDR y,
    GM_ADDR scale,
    GM_ADDR workSpace,
    GM_ADDR tiling)
{
    SetSysWorkspace(workSpace);
    
    if (x == nullptr || rot == nullptr || y == nullptr || scale == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);
    __gm__ uint8_t *userWorkspace = GetUserWorkspace(workSpace);
    if (userWorkspace == nullptr) {
        return;
    }

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;

    RotateQuantOpt::InitParams params;
    params.x = x;
    params.rot = rot;
    params.y = y;
    params.scale = scale;
    params.workspace = userWorkspace;
    params.pipe = &pipe;
    params.tilingData = &tilingData;

    if (TILING_KEY_IS(0UL)) {
        using aType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
        using bType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
        using cType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
        using MT = matmul::MatmulImpl<aType, bType, cType, cType, CFG_MDL>;
        MT mm;
        mm.Init(&tilingData.matmulTiling, &pipe);

        if (tilingData.dstType == 0) {
            RotateQuant<bfloat16_t, int8_t, MT> op(mm);
            op.Init(params);
            op.Process();
        } else {
            RotateQuant<bfloat16_t, int4b_t, MT> op(mm);
            op.Init(params);
            op.Process();
        }
    } else if (TILING_KEY_IS(1UL)) {
        using aType = MatmulType<TPosition::GM, CubeFormat::ND, float16_t>;
        using bType = MatmulType<TPosition::GM, CubeFormat::ND, float16_t>;
        using cType = MatmulType<TPosition::GM, CubeFormat::ND, float16_t>;
        using MT = matmul::MatmulImpl<aType, bType, cType, cType, CFG_MDL>;
        MT mm;
        mm.Init(&tilingData.matmulTiling, &pipe);

        if (tilingData.dstType == 0) {
            RotateQuant<float16_t, int8_t, MT> op(mm);
            op.Init(params);
            op.Process();
        } else {
            RotateQuant<float16_t, int4b_t, MT> op(mm);
            op.Init(params);
            op.Process();
        }
    } 
}
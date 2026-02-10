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
 * \file fake_mx_quant_tail_axis.cpp
 * \brief
 */

#include "arch35/fake_mx_quant_tail_axis.h"
#include "arch35/fake_mx_quant_tilingdata.h"

#define TILING_KEY_TAIL_AXIS_FP16_FP4E2M1_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 110
#define TILING_KEY_TAIL_AXIS_FP16_FP4E2M1_SCALE_ALG_TWO_QUANT_TAIL_AXIS 112
#define TILING_KEY_TAIL_AXIS_BF16_FP4E2M1_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 210
#define TILING_KEY_TAIL_AXIS_BF16_FP4E2M1_SCALE_ALG_TWO_QUANT_TAIL_AXIS 212
#define TILING_KEY_TAIL_AXIS_FP16_FP4E1M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 120
#define TILING_KEY_TAIL_AXIS_BF16_FP4E1M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 220
#define TILING_KEY_TAIL_AXIS_FP16_FP8E4M3FN_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 130
#define TILING_KEY_TAIL_AXIS_FP16_FP8E4M3FN_SCALE_ALG_ONE_QUANT_TAIL_AXIS 131
#define TILING_KEY_TAIL_AXIS_BF16_FP8E4M3FN_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 230
#define TILING_KEY_TAIL_AXIS_BF16_FP8E4M3FN_SCALE_ALG_ONE_QUANT_TAIL_AXIS 231
#define TILING_KEY_TAIL_AXIS_FP16_FP8E5M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 140
#define TILING_KEY_TAIL_AXIS_FP16_FP8E5M2_SCALE_ALG_ONE_QUANT_TAIL_AXIS 141
#define TILING_KEY_TAIL_AXIS_BF16_FP8E5M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS 240
#define TILING_KEY_TAIL_AXIS_BF16_FP8E5M2_SCALE_ALG_ONE_QUANT_TAIL_AXIS 241

// 百位数为1、2，分别表示输入类型是float16、bfloat16;
// 十位数为1、2、3、4，分别表示中间量化类型是float4_e2m1、float4_e1m2、float8_e4m3fn、float8_e5m2;
// 个位数为0、1、2，分别表示scaleAlg是OCP实现、cuBLAS实现、Dynamic Dtype Range实现

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace FakeMxQuant;

extern "C" __global__ __aicore__ void fake_mx_quant(GM_ADDR x, GM_ADDR yOut, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FakeMxQuantTilingData);
    GET_TILING_DATA_WITH_STRUCT(FakeMxQuantTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

    if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_FP16_FP4E2M1_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<half, fp4x2_e2m1_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_FP16_FP4E2M1_SCALE_ALG_TWO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<half, fp4x2_e2m1_t, 2> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_BF16_FP4E2M1_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<bfloat16_t, fp4x2_e2m1_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_BF16_FP4E2M1_SCALE_ALG_TWO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<bfloat16_t, fp4x2_e2m1_t, 2> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_FP16_FP4E1M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<half, fp4x2_e1m2_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_BF16_FP4E1M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<bfloat16_t, fp4x2_e1m2_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_FP16_FP8E4M3FN_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<half, fp8_e4m3fn_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_FP16_FP8E4M3FN_SCALE_ALG_ONE_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<half, fp8_e4m3fn_t, 1> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_BF16_FP8E4M3FN_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<bfloat16_t, fp8_e4m3fn_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_BF16_FP8E4M3FN_SCALE_ALG_ONE_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<bfloat16_t, fp8_e4m3fn_t, 1> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_FP16_FP8E5M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<half, fp8_e5m2_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_FP16_FP8E5M2_SCALE_ALG_ONE_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<half, fp8_e5m2_t, 1> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_BF16_FP8E5M2_SCALE_ALG_ZERO_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<bfloat16_t, fp8_e5m2_t, 0> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_TAIL_AXIS_BF16_FP8E5M2_SCALE_ALG_ONE_QUANT_TAIL_AXIS)) {
        FakeMxQuant::FakeMxQuantTailAxis<bfloat16_t, fp8_e5m2_t, 1> op;
        op.Init(x, yOut, &tilingData);
        op.Process();
    }

#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
}
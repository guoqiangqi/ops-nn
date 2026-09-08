/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_conv2d.cpp
 * \brief entry point for the fused conv1+conv2 operator -- MC62 (5102)
 *
 * ABI（op_host/fused_conv2d_def.cpp 是同一份声明）：
 *
 *   x        [N, Ci, Hi, Wi]                       fp16 或 int8，NCHW 字节序
 *   filter1  [C1*kh*kw, Cout1/16, 16, C0]          FRACTAL_Z of [Cout1, Ci, kh, kw]
 *   bias1    [Cout1]        可选                    fp16 通路 fp16 / int8 通路 int32
 *   filter2  [MidC1*kh*kw, Cout2/16, 16, C0]       FRACTAL_Z of [Cout2, Cout1, kh, kw]
 *   bias2    [Cout2]        可选
 *   y        [N, Cout2, Ho2, Wo2]                  和 x 同 dtype，NCHW 字节序
 *
 * C0 = 32 / sizeof(元素)，也就是 fp16 16、int8 32。C1 = Ci / C0。
 *
 * 形状是**运行期**的：这个入口把 tiling 里的形状字段原样打包成
 * FusedConv2dShape::Params，kernel 用 DeriveWithHb() 推出整套几何。host 的 tiling
 * 调的是同一个函数，两边不可能分家。
 *
 * 纯 cube：整个算子一条向量指令都没有 —— NCHW->NC1HWC0 由 MTE2 的 Dn2Nz 做，
 * 两次量化和两次 relu 由 fixpipe 随路做。所以核类型是 AIC_ONLY。
 */

#define K_MAX_SHAPE_DIM 0

#include "arch35/fused_conv2d_impl.h"

using namespace AscendC;

// 纯 cube。上一版被迫用 AICORE 是因为要做片上量化：AIC_ONLY 下框架按「只有 cube、
// 没有 UB」给资源，TPipe::InitBuffer 拿不到真实 UB，所有 GM->UB 搬运静默落空、
// 第一条向量指令 SIGSEGV。现在没有 UB 需求，那条约束不存在了。
// 注意 UT 侧要跟着用 SetKernelMode(AIC_MODE)。
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

extern "C" __global__ __aicore__ void fused_conv2d(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1, GM_ADDR filter2,
                                                   GM_ADDR bias2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    GET_TILING_DATA(tilingData, tiling);

    FusedConv2d::KernelArgs a;
    a.shape.n = (int)tilingData.batch;
    a.shape.ci = (int)tilingData.cin;
    a.shape.hi = (int)tilingData.hin;
    a.shape.wi = (int)tilingData.win;
    a.shape.cout1 = (int)tilingData.cout1;
    a.shape.cout2 = (int)tilingData.cout2;
    a.shape.kh = (int)tilingData.kh;
    a.shape.kw = (int)tilingData.kw;
    a.shape.stride1 = (int)tilingData.stride1;
    a.shape.stride2 = (int)tilingData.stride2;
    a.shape.padH1 = (int)tilingData.padH1;
    a.shape.padW1 = (int)tilingData.padW1;
    a.shape.padH2 = (int)tilingData.padH2;
    a.shape.padW2 = (int)tilingData.padW2;
    a.shape.elemBytes = (int)tilingData.elemBytes;
    a.hb = (int)tilingData.hb;
    a.chunksPerCore = (int)tilingData.chunksPerCore;
    a.chunkTotal = (int)tilingData.chunkTotal;
    a.fixedShift1 = (uint8_t)tilingData.fixedShift1;
    a.fixedShift2 = (uint8_t)tilingData.fixedShift2;
    a.hasBias1 = tilingData.hasBias1 != 0;
    a.hasBias2 = tilingData.hasBias2 != 0;
    a.relu1 = tilingData.relu1 != 0;
    a.relu2 = tilingData.relu2 != 0;
    a.quantScale1 = (uint64_t)tilingData.quantScale1;
    a.quantScale2 = (uint64_t)tilingData.quantScale2;

    // DefaultCfg 就是构建按 binary.json 给的那对 DTYPE_X / DTYPE_Y。
    FusedConv2d::FusedConv2dKernel<FusedConv2d::DefaultCfg>(x, filter1, bias1, filter2, bias2, y, a);
}

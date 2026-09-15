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
 *   filter1  [Ci/WC0*kh*kw, Cout1/16, 16, WC0]     FRACTAL_Z of [Cout1, Ci, kh, kw]
 *   bias1    [Cout1]        可选                    fp16 通路 fp16 / int8 通路 int32
 *   filter2  [Cout1/WC0*kh*kw, Cout2/16, 16, WC0]  FRACTAL_Z of [Cout2, Cout1, kh, kw]
 *   bias2    [Cout2]        可选
 *   dequant_scale2  [Cout2]  可选               uint64，per-channel 反量化系数
 *   quant_scale1    [Cout1]  可选               uint64，int8 mid 的 per-channel VREQ8
 *   quant_scale2    [Cout2]  可选               uint64，int8 y 的 per-channel VREQ8
 *   y        [N, Cout2, Ho2, Wo2]                  NCHW 字节序。dtype：带了
 *                                                  dequant_scale2 就是 fp16，否则和 x 同
 *
 * WC0 = 32 / sizeof(filter element)。A16W8 的 x C0=16，而 int8 filter/mid 的 C0=32。
 *
 * 形状是**运行期**的，但**几何是 host 算好的**：tiling 里存的就是
 * FusedConv2dShape::FlatGeom 的每一个字段，这个入口原样抄过来，kernel 直接用。
 * 算几何的地方仍然只有共用头的 DeriveWithHb() 一处（host 侧的 tiling 调它），
 * kernel 连重算的机会都没有 —— 上一版 kernel 也跑一遍 DeriveWithHb()，功能等价，
 * 但那五百多个整数除法把 scalar 时间从 3.8us 抬到了 18.9us。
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
                                                   GM_ADDR bias2, GM_ADDR dequant_scale2, GM_ADDR quant_scale1,
                                                   GM_ADDR quant_scale2, GM_ADDR y,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    GET_TILING_DATA(tilingData, tiling);

    FusedConv2d::KernelArgs a;
    // 几何逐字段抄进来。清单在共用头的 FC2D_FLAT_FIELDS 里 —— tiling 那边下发用的
    // 是同一张清单，所以这里不可能少读一个字段，也不可能把两个字段读串。
#define FC2D_GET_FIELD(member, name) a.g.member = (int)tilingData.name;
    FC2D_FLAT_FIELDS(FC2D_GET_FIELD)
#undef FC2D_GET_FIELD

    a.fixedShift1 = (uint8_t)tilingData.fixedShift1;
    a.fixedShift2 = (uint8_t)tilingData.fixedShift2;
    a.hasBias1 = tilingData.hasBias1 != 0;
    a.hasBias2 = tilingData.hasBias2 != 0;
    a.relu1 = tilingData.relu1 != 0;
    a.relu2 = tilingData.relu2 != 0;
    // DefaultCfg 按 binary.json 的 DTYPE_X / DTYPE_FILTER1 / DTYPE_FILTER2 / DTYPE_Y 实例化。
    FusedConv2d::FusedConv2dKernel<FusedConv2d::DefaultCfg>(
        x, filter1, bias1, filter2, bias2, dequant_scale2, quant_scale1, quant_scale2, y, a);
}

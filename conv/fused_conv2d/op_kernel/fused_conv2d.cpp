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
 * \brief entry point for the fused conv1+conv2 operator -- INT8 / MC62 (5102)
 *
 * THE ABI IS PINNED. Both the host and the kernel UT must match it exactly:
 *
 *   x        [C1*Hi*Wi, C0]  int8    C1 = 2, C0 = 32, Hi = 288, Wi = 112
 *   filter1  [Cout1, K1]     int8    Cout1 = 64, K1 = 576, K-order (c1, kh, kw, c0)
 *   bias1    [Cout1]         int32
 *   scale1   [Cout1]         uint64  conv1 -> mid requant table, VREQ8 encoding
 *   filter2  [Cout2, K2]     int8    Cout2 = 64, K2 = 576, same K-order
 *   bias2    [Cout2]         int32
 *   scale2   [Cout2]         uint64  conv2 -> y requant table
 *   y        [Ho2*Wo2, Cout2] int8   Ho2 = 144, Wo2 = 56
 *
 * The scale tables are OPERATOR INPUTS carrying already-packed uint64 entries;
 * the kernel does not compute them. Encoding (bit 46 included) is documented at
 * L0C2L1_VREQ8 in arch35/fused_conv2d_tensorutils.h.
 *
 * Cube-only: there is no vector work in this operator at all, and none may be
 * added -- 5102 runs MIX_AIC_1_1, so a cube<->vec handoff does not exist here.
 */

#define K_MAX_SHAPE_DIM 0

#include "arch35/fused_conv2d_impl.h"

using namespace AscendC;

// 纯 cube：这一版一条向量指令都没有（量化删了，NCHW->NC1HWC0 由 MTE2 的 Dn2Nz
// 做，两次 relu 由 fixpipe 随路做）。所以核类型改回 AIC_ONLY。
//
// 上一版被迫用 AICORE 是因为要做片上量化：AIC_ONLY 下框架按「只有 cube、没有 UB」
// 给资源，TPipe::InitBuffer 拿不到真实 UB，所有 GM->UB 搬运静默落空、第一条向量
// 指令 SIGSEGV。现在没有 UB 需求，那条约束不存在了。
// 注意 UT 侧要跟着从 SetKernelMode(AIV_MODE) 改回 AIC_MODE。
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

extern "C" __global__ __aicore__ void fused_conv2d(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1, GM_ADDR filter2,
                                                   GM_ADDR bias2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    GET_TILING_DATA(tilingData, tiling);

    // 两个定点定标由 tiling 从算子属性搬过来 —— kernel 侧零开销。
    FusedConv2d::FusedConv2dKernel(x, filter1, bias1, filter2, bias2, y, tilingData.chunksPerCore,
                                   tilingData.chunkTotal, (uint8_t)tilingData.fixedShift1,
                                   (uint8_t)tilingData.fixedShift2, tilingData.hasBias1 != 0,
                                   tilingData.hasBias2 != 0, tilingData.relu1 != 0, tilingData.relu2 != 0,
                                   (uint64_t)tilingData.quantScale1, (uint64_t)tilingData.quantScale2);
}

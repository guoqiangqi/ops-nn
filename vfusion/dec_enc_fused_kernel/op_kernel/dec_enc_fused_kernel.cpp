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
 * \file dec_enc_fused_kernel.cpp
 * \brief DecEncFusedKernel 的算子入口
 *
 * ABI 是定死的 —— op_host/dec_enc_fused_kernel_def.cpp 和 kernel UT 必须和这个参数
 * 表逐项对上，顺序也一样：
 *   x, channelScale, globalExponent, globalBias, channelMix, tileScale, tileExponent, tileBias, tileMix, y
 */

#include "kernel_operator.h"
#include "arch35/dec_enc_fused_kernel_struct.h"
#include "arch35/dec_enc_fused_kernel_impl.h"

using namespace AscendC;

// 纯向量算子：全部计算在 VEC 流水上，一条 cube 指令都没有。不声明的话构建还会编一个
// AIC 变体，那边没有向量寄存器通路，MicroAPI 的每一条都编不过。
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

extern "C" __global__ __aicore__ void dec_enc_fused_kernel(GM_ADDR x, GM_ADDR channelScale, GM_ADDR globalExponent, GM_ADDR globalBias,
                                                           GM_ADDR channelMix, GM_ADDR tileScale, GM_ADDR tileExponent, GM_ADDR tileBias,
                                                           GM_ADDR tileMix, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    REGISTER_TILING_DEFAULT(DecEncFusedKernelTilingData);
    GET_TILING_DATA(tilingData, tiling);

    // 仓里**唯一**提到 tiling 字段名的地方。kernel 主体收的是自己的 KernelGeom，
    // 理由见 arch35/dec_enc_fused_kernel_impl.h 里 KernelGeom 的注释。
    DecEncFusedKernel::KernelGeom geom;
    geom.rowsPerTile = static_cast<int32_t>(tilingData.rowsPerTile);
    geom.colsPerTile = static_cast<int32_t>(tilingData.colsPerTile);
    geom.tilesPerBlock = static_cast<int32_t>(tilingData.tilesPerBlock);
    geom.tileTotal = static_cast<int32_t>(tilingData.tileTotal);
    geom.chTileElems = static_cast<int32_t>(tilingData.chTileElems);
    geom.tilesPerCore = static_cast<int32_t>(tilingData.tilesPerCore);

    DecEncFusedKernel::DecEncFusedKernelOp op(pipe);
    op.Init(x, channelScale, globalExponent, globalBias, channelMix, tileScale, tileExponent, tileBias, tileMix, y, geom);
    op.Process();
}

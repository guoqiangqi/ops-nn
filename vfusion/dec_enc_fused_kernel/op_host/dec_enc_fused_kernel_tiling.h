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
 * \file dec_enc_fused_kernel_tiling.h
 * \brief DecEncFusedKernel 的 tiling data
 *
 * 这里下发的是**算好的几何**，不是算几何的原料。几何本身全在
 * op_kernel/dec_enc_fused_kernel_shape.h 里，host 调 PickRowsPerTile() +
 * DeriveWithRows() 算完逐字段下发，kernel 读成局部量直接用。
 *
 * 这一版形状写死，所以这些字段对一个二进制而言其实都是常量 —— 照样逐字段下发，
 * 不让 kernel 自己再推一遍。理由见 shape.h 开头那段纪律：同仓 fused_conv2d 曾因为
 * host 和 kernel 各推一份几何而少写了三分之二的输出，上板才发现。
 *
 * 真正随环境变的只有 blockDim 和 tilesPerCore（取决于平台报多少个 AIV）。
 */

#ifndef DEC_ENC_FUSED_KERNEL_TILING_H
#define DEC_ENC_FUSED_KERNEL_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DecEncFusedKernelTilingData)
// ---- 分块几何。由 DeriveWithRows() 算出，kernel 不得自行推导 ----
TILING_DATA_FIELD_DEF(uint32_t, rowsPerTile);   // 一个分块多少行
TILING_DATA_FIELD_DEF(uint32_t, colsPerTile);   // 一个分块多少列（= BLK_W = 960）
TILING_DATA_FIELD_DEF(uint32_t, tilesPerBlock); // 一个空间块切成多少分块
TILING_DATA_FIELD_DEF(uint32_t, tileTotal);     // 全图分块数
TILING_DATA_FIELD_DEF(uint32_t, chTileElems);   // 一个通道分块的元素数
// ---- 分核 ----
TILING_DATA_FIELD_DEF(uint32_t, tilesPerCore); // ceil(tileTotal / blockDim)
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DecEncFusedKernel, DecEncFusedKernelTilingData)
} // namespace optiling

#endif // DEC_ENC_FUSED_KERNEL_TILING_H

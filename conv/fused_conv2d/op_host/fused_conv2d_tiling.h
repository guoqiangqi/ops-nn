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
 * \file fused_conv2d_tiling.h
 * \brief tiling data for the fused conv1+conv2 operator
 */

#ifndef FUSED_CONV2D_TILING_H
#define FUSED_CONV2D_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// The kernel's L1/L0 geometry is fixed at compile time (see
// fused_conv2d_geometry.h): it is chosen so that the whole conv1 output chunk
// stays resident in L1, which only closes for one shape family. Tiling
// therefore carries no split factors -- it carries the shape it verified and
// the chunk range each core owns, and refuses anything it cannot serve.
BEGIN_TILING_DATA_DEF(FusedConv2dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, cin);
TILING_DATA_FIELD_DEF(uint32_t, hin);
TILING_DATA_FIELD_DEF(uint32_t, win);
TILING_DATA_FIELD_DEF(uint32_t, cout1);
TILING_DATA_FIELD_DEF(uint32_t, cout2);
TILING_DATA_FIELD_DEF(uint32_t, ho2);
TILING_DATA_FIELD_DEF(uint32_t, wo2);
TILING_DATA_FIELD_DEF(uint32_t, chunkTotal);     // number of output row-chunks
TILING_DATA_FIELD_DEF(uint32_t, chunksPerCore);  // ceil(chunkTotal / blockDim)
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
// 定点定标，每层一个，来自算子属性 fixed_shift1 / fixed_shift2，范围 [0, 58]。
// 它决定 fp16 操作数在 cube 里转成定点后二进制小数点的位置 —— 一个以 2 为底的
// per-tensor 缩放，按每层数值范围标定。kernel 用原值发 mmad，用 58-它 发 fixpipe
// 和 L1->BT（三个方向不一样，写反了不报错只是数值差一个 2 的幂）。
TILING_DATA_FIELD_DEF(uint32_t, fixedShift1);
TILING_DATA_FIELD_DEF(uint32_t, fixedShift2);
// bias 是可选输入；relu 是可选属性。都按 0/1 下发，kernel 侧转成 bool。
TILING_DATA_FIELD_DEF(uint32_t, hasBias1);
TILING_DATA_FIELD_DEF(uint32_t, hasBias2);
TILING_DATA_FIELD_DEF(uint32_t, relu1);
TILING_DATA_FIELD_DEF(uint32_t, relu2);
// int8 量化通路的标量重量化系数（一个 float 的位型）。fp16 通路不用 —— 那边的
// 缩放全由 fixedShift 完成，fixpipe 在 DEQF16 模式下根本不看 deqScalar。
TILING_DATA_FIELD_DEF(uint32_t, quantScale1);
TILING_DATA_FIELD_DEF(uint32_t, quantScale2);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedConv2d, FusedConv2dTilingData)
} // namespace optiling

#endif // FUSED_CONV2D_TILING_H

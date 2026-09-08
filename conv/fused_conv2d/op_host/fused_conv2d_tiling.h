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
// 下发的东西刻意只有两类：
//   1. FusedConv2dShape::Params 的每一个字段（形状 + 卷积超参 + 元素宽度）
//   2. tiling 自己做的**唯一一个决定** —— band 高度 hb，以及由它派生的分核区间
//
// 别的一切（L1 地址表、两张 M 分块表、K 切分、L0B 折几段、每个 band 的四个 pad）
// kernel 自己用 DeriveWithHb() + MakeBand() 从这些字段推，**和 host 调的是同一个
// 函数**。所以这里不再有「host 算一份、kernel 算一份」的空间 —— 那正是上一次
// 「host 说 8 个 chunk、kernel 按 24 个分带、输出只写了 1/3」的成因。
BEGIN_TILING_DATA_DEF(FusedConv2dTilingData)
// ---- FusedConv2dShape::Params ----
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, cin);
TILING_DATA_FIELD_DEF(uint32_t, hin);
TILING_DATA_FIELD_DEF(uint32_t, win);
TILING_DATA_FIELD_DEF(uint32_t, cout1);
TILING_DATA_FIELD_DEF(uint32_t, cout2);
TILING_DATA_FIELD_DEF(uint32_t, kh);
TILING_DATA_FIELD_DEF(uint32_t, kw);
TILING_DATA_FIELD_DEF(uint32_t, stride1);
TILING_DATA_FIELD_DEF(uint32_t, stride2);
TILING_DATA_FIELD_DEF(uint32_t, padH1);
TILING_DATA_FIELD_DEF(uint32_t, padW1);
TILING_DATA_FIELD_DEF(uint32_t, padH2);
TILING_DATA_FIELD_DEF(uint32_t, padW2);
// 2 = fp16 定点，1 = int8 量化。kernel 会拿它和自己编译期的 sizeof(FmT) 核对 ——
// 对不上说明 binary.json 的 dtype 组合选错了，L1 地址表会按错误的 C0 排。
TILING_DATA_FIELD_DEF(uint32_t, elemBytes);

// ---- tiling 的决定 ----
// 一个 band 出多少行 conv2 输出。它同时决定 L1 占用、chunk 数和两张分块表，
// 由 PickHb() 在「L1 装得下」的候选里按「轮数 x 每 band 的 conv1 行数」最小选出。
TILING_DATA_FIELD_DEF(uint32_t, hb);
TILING_DATA_FIELD_DEF(uint32_t, chunkTotal);    // batch * (ho2 / hb)
TILING_DATA_FIELD_DEF(uint32_t, chunksPerCore); // ceil(chunkTotal / blockDim)
TILING_DATA_FIELD_DEF(uint32_t, blockDim);

// ---- 逐层的量化配置（和形状无关）----
// 定点定标，每层一个，来自算子属性 fixed_shift1 / fixed_shift2，范围 [0, 58]。
// kernel 用原值发 mmad，用 58-它 发 fixpipe 和 L1->BT（三个方向不一样，写反了
// 不报错只是数值差一个 2 的幂）。只有 fp16 通路用得上。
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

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
 *
 * ---------------------------------------------------------------------------
 * 这里下发的是**算好的几何**，不是算几何的原料
 * ---------------------------------------------------------------------------
 * 上一版只发 Params + hb，kernel 自己调 DeriveWithHb() 复原。功能上没问题（host
 * 和 device 调的是同一个函数），但上板量出来代价很硬：DeriveWithHb 里有两轮
 * PickTileK（各几十次试探、每次四五个整数除法）、两轮 PickL0bChunks、一遍逐 band
 * 校验，还有按值返回的 129 个 int 的分块表 —— scalar 时间从 3.8us 涨到 18.9us，
 * 而这些数对一次 launch 而言**全是常量**。
 *
 * 所以现在照 conv2d_v2 的做法：tiling 在 host 侧把几何算完，逐字段下发，kernel
 * 把每个字段读成 const 局部量直接用。
 *
 * 字段顺序和 FusedConv2dShape::FlatGeom **必须**一一对应 —— 对不上不会报错，
 * kernel 只是读到相邻字段的值然后算出一堆错数。tiling UT 里有一条
 * flat_geom_field_order 钉住这件事。
 */

#ifndef FUSED_CONV2D_TILING_H
#define FUSED_CONV2D_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedConv2dTilingData)
// ---- 形状。img2col / Dn2Nz 直接要这些，不是用来再推导的 ----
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

// ---- 派生几何 ----
TILING_DATA_FIELD_DEF(uint32_t, c0);
TILING_DATA_FIELD_DEF(uint32_t, ho1);
TILING_DATA_FIELD_DEF(uint32_t, wo1);
TILING_DATA_FIELD_DEF(uint32_t, ho2);
TILING_DATA_FIELD_DEF(uint32_t, wo2);
TILING_DATA_FIELD_DEF(uint32_t, k1);
TILING_DATA_FIELD_DEF(uint32_t, k2);
// 一个 band 出多少行 conv2 输出。它同时决定 L1 占用、chunk 数和两张分块表，
// 由 PickHb() 在「L1 装得下」的候选里按「轮数 x 每 band 的 conv1 行数」最小选出。
TILING_DATA_FIELD_DEF(uint32_t, hb);
TILING_DATA_FIELD_DEF(uint32_t, nchunk);        // ho2 / hb
// 列方向的分核。一个 chunk = 一个 band x 一个列段；Ho2 只有一行的形状在行方向
// 一点并行度都没有，不切列就只有一个核在干活。
TILING_DATA_FIELD_DEF(uint32_t, wseg);          // 一段出多少列 conv2 输出
TILING_DATA_FIELD_DEF(uint32_t, nwseg);         // ceil(wo2 / wseg)
TILING_DATA_FIELD_DEF(uint32_t, chunkTotal);    // batch * nchunk * nwseg
TILING_DATA_FIELD_DEF(uint32_t, chunksPerCore); // ceil(chunkTotal / blockDim)
TILING_DATA_FIELD_DEF(uint32_t, midRows);       // 一个 band 的窗口跨度（含补零）
// conv1 的 M 子块上限，单位是**位置**（扁平的输出下标），不是行。
TILING_DATA_FIELD_DEF(uint32_t, mMax1);
// conv2 的 M 子块上限。分块表本身逐 chunk 现算（最后一个列段窄一点，表不一样）。
TILING_DATA_FIELD_DEF(uint32_t, mMax2);
TILING_DATA_FIELD_DEF(uint32_t, tileK1);
TILING_DATA_FIELD_DEF(uint32_t, tileK2);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunks1);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunkK1);
TILING_DATA_FIELD_DEF(uint32_t, tilesPerChunk1);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunks2);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunkK2);
TILING_DATA_FIELD_DEF(uint32_t, tilesPerChunk2);
TILING_DATA_FIELD_DEF(uint32_t, l0bElems);
TILING_DATA_FIELD_DEF(uint32_t, l0cElems);
// L1 常驻段，字节地址（每段 512 对齐）
TILING_DATA_FIELD_DEF(uint32_t, fmAddr);
TILING_DATA_FIELD_DEF(uint32_t, fmElems);
TILING_DATA_FIELD_DEF(uint32_t, midAddr);
TILING_DATA_FIELD_DEF(uint32_t, midElems);
TILING_DATA_FIELD_DEF(uint32_t, w1Addr);
TILING_DATA_FIELD_DEF(uint32_t, w1Elems);
TILING_DATA_FIELD_DEF(uint32_t, w2Addr);
TILING_DATA_FIELD_DEF(uint32_t, w2Elems);
TILING_DATA_FIELD_DEF(uint32_t, b1Addr);
TILING_DATA_FIELD_DEF(uint32_t, b2Addr);
// conv2 的 per-channel 反量化表（int8 进 / fp16 出那条通路）。不带这条通路时
// 这一段长度为 0，dq2Addr 只是 b2 段的末尾地址，kernel 不会去碰。
TILING_DATA_FIELD_DEF(uint32_t, dq2Addr);
// GM 侧一张图的元素数 + 一张输出图的位置数
TILING_DATA_FIELD_DEF(uint32_t, xPlane);
TILING_DATA_FIELD_DEF(uint32_t, yPlane);
TILING_DATA_FIELD_DEF(uint32_t, yPlaneM);

// ---- 分核 ----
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

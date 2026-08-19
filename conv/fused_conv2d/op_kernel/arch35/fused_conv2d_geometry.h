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
 * \file fused_conv2d_geometry.h
 * \brief compile-time geometry of the fused conv1+conv2 operator
 *
 * Every constant here is load-bearing and the set is jointly constrained; do
 * not change one in isolation. The host tiling in
 * op_host/op_tiling/fused_conv2d_tiling.cpp checks the incoming shape against
 * these values and refuses anything else, so a mismatch is a clean error at
 * tiling time rather than wrong numbers at run time.
 */

#ifndef FUSED_CONV2D_GEOMETRY_H
#define FUSED_CONV2D_GEOMETRY_H

namespace FusedConv2D {

constexpr int C0 = 16;

// conv1: x[1, 64, 288, 112] fp16, 3x3, stride 2, pad 1  ->  [1, 64, 144, 56]
constexpr int CI = 64;
constexpr int HI = 288;
constexpr int WI = 112;
constexpr int C1 = CI / C0; // 4
constexpr int COUT1 = 64;
constexpr int STRIDE1 = 2;
constexpr int HO1 = 144;
constexpr int WO1 = 56;

// conv2: mid[1, 64, 144, 56] fp16, 3x3, stride 1, pad 1  ->  y[1, 64, 144, 56]
constexpr int COUT2 = 64;
constexpr int HO2 = 144;
constexpr int WO2 = 56;

constexpr int K1 = C1 * 3 * 3 * C0;    // 576, ordered (c1, kh, kw, c0)
constexpr int K2 = (COUT1 / C0) * 3 * 3 * C0; // 576

// Output rows per chunk. HB drives everything: it fixes how many conv1 rows
// must be resident (MID_ROWS = HB + 2, the 3x3 halo) and hence how many input
// rows must be staged (XROWS).
constexpr int HB = 6;
constexpr int NCHUNK = HO2 / HB;               // 24
constexpr int MID_ROWS = HB + 2;               // 8
constexpr int XROWS = STRIDE1 * (MID_ROWS - 1) + 3; // 17

constexpr int M1 = MID_ROWS * WO1; // 448 rows of conv1 output held in L1
constexpr int M2 = HB * WO2;       // 336 rows of conv2 output per chunk

// conv1's K is walked in two halves so that only half the input channels need
// to be resident at once; each half is 9 tiles of 32.
constexpr int CIN_BLOCKS = 2;
constexpr int STRIPS_PER_BLOCK = C1 / CIN_BLOCKS; // 2
constexpr int TILE_K1 = 32;
constexpr int TILE_K2 = 48;
constexpr int KBLK = K1 / CIN_BLOCKS;             // 288
constexpr int TILES_PER_BLOCK = KBLK / TILE_K1;   // 9
constexpr int TILES1 = K1 / TILE_K1;              // 18
constexpr int TILES2 = K2 / TILE_K2;              // 12

constexpr int PLANE_IN = HI * WI; // 32256, one C1 plane of the NC1HWC0 input
// Highest conv1 output row a chunk may start staging from: beyond this the
// window would run past the bottom of the conv1 image.
constexpr int A_LAST = HO1 - MID_ROWS; // 136

} // namespace FusedConv2D

#endif // FUSED_CONV2D_GEOMETRY_H

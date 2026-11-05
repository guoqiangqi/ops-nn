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
 * \file cube_tile_common.hpp
 * \brief Cube-unit buffer sizes, tile views and pipe primitives shared by the cube fast Hadamard kernels.
 */

#ifndef FAST_HADAMARD_COMMON_CUBE_TILE_COMMON_HPP
#define FAST_HADAMARD_COMMON_CUBE_TILE_COMMON_HPP

#include "experimental/matmul/common/fast_hadamard/op_includes.hpp"

namespace ascend_ops {
namespace FastHadamardCube {
using namespace pto;

// On-chip buffers of one A2/A3 cube unit; every layout static_assert is against these.
constexpr uint32_t L1_BYTES = 512 * 1024;
constexpr uint32_t L0AB_BYTES = 64 * 1024;
constexpr uint32_t L0C_BYTES = 128 * 1024;

constexpr uint32_t FRACTAL_SIZE = 16;

constexpr uint32_t HALF_BYTES = 2;
constexpr uint32_t FLOAT_BYTES = 4;

constexpr bool OnesidedHResident(uint32_t n) { return 2U * n * n * HALF_BYTES <= L0AB_BYTES; }

constexpr bool TwosidedDenseShallowFits(uint32_t rows, uint32_t cols, uint32_t samples)
{
    const uint32_t tileBytes = samples * rows * cols * HALF_BYTES;
    return rows * rows * HALF_BYTES + tileBytes <= L0AB_BYTES && cols * cols * HALF_BYTES + tileBytes <= L0AB_BYTES &&
           2U * samples * rows * cols * FLOAT_BYTES <= L0C_BYTES;
}

constexpr uint32_t MatSubFactor(uint32_t f, uint32_t blockM, bool blockIt)
{
    return (!blockIt || blockM >= f) ? f : blockM;
}
constexpr bool FactorIsBlocked(uint32_t f, uint32_t blockM, bool blockIt)
{
    return MatSubFactor(f, blockM, blockIt) < f;
}

PTO_INTERNAL uint32_t DivRoundUp(uint32_t x, uint32_t y) { return (x + y - 1) / y; }

// H_f[i][j] = (-1)^popcount(i & j). PopcountParity isw ritten this way instead of popcount % 2U
// so a compiler optimises operations away when j is a constant, e.g. from loop unrolling.
#define POPCOUNT_PARITY_BODY \
    {                        \
        uint32_t v = i & j;  \
        v ^= v >> 16;        \
        v ^= v >> 8;         \
        v ^= v >> 4;         \
        v ^= v >> 2;         \
        v ^= v >> 1;         \
        return v & 1U;       \
    }

PTO_INTERNAL uint32_t PopcountParity(uint32_t i, uint32_t j) POPCOUNT_PARITY_BODY;
constexpr uint32_t PopcountParity(uint32_t i, uint32_t j) POPCOUNT_PARITY_BODY;

#undef POPCOUNT_PARITY_BODY

// pto pulls pto_tile.hpp in for the AI core passes only: the host pass of the same TU must
// not see the templates below. Everything above is host-usable.
#if defined(__CCE_AICORE__)

// The only Mat layout TLOAD / TMOV / TEXTRACT accept on A2/A3.
template <uint32_t Rows, uint32_t Cols>
using MatTile = Tile<TileType::Mat, half, Rows, Cols, BLayout::ColMajor, Rows, Cols, SLayout::RowMajor, 512>;

// Rows is a template parameter but the TRANSFERS are not, so a tile can move fewer rows
// than it computes -- which is how one masked ring tile carries a core's remainder.
template <uint32_t Rows, uint32_t Cols, int RowValid>
using MatTileV = Tile<TileType::Mat, half, Rows, Cols, BLayout::ColMajor, RowValid, Cols, SLayout::RowMajor, 512>;

template <uint32_t Rows, uint32_t Cols>
using GmTile = GlobalTensor<half, TileShape2D<half, Rows, Cols, pto::Layout::ND>,
                            BaseShape2D<half, Rows, Cols, pto::Layout::ND>, pto::Layout::ND>;

template <uint32_t Rows, uint32_t Cols>
using GmTileDyn = GlobalTensor<half, TileShape2D<half, DYNAMIC, Cols, pto::Layout::ND>,
                               BaseShape2D<half, Rows, Cols, pto::Layout::ND>, pto::Layout::ND>;

// Block-column major over 16x16 row-major fractals.
template <uint32_t Rows, uint32_t Cols>
using GmNz = GlobalTensor<half, TileShape2D<half, Rows, Cols, pto::Layout::NZ>,
                          BaseShape2D<half, Rows, Cols, pto::Layout::NZ>, pto::Layout::NZ>;

// Masked, so a short tile keeps the burst. ND is Shape<1,1,1,rows,cols> so its row count
// is DIM_3; NZ is Shape<1,cols/C0,rows/16,16,C0> so it is DIM_2 and counts FRACTALS.
template <uint32_t Rows, uint32_t Cols>
using GmNzDyn = GlobalTensor<half, TileShape2D<half, DYNAMIC, Cols, pto::Layout::NZ>,
                             BaseShape2D<half, Rows, Cols, pto::Layout::NZ>, pto::Layout::NZ>;

#endif // __CCE_AICORE__

} // namespace FastHadamardCube
} // namespace ascend_ops

#endif // FAST_HADAMARD_COMMON_CUBE_TILE_COMMON_HPP

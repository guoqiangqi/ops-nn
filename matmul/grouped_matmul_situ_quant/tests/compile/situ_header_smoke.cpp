// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Intentionally no global "using namespace AscendC": each component header
// must resolve its own AscendC symbols regardless of the caller's namespace.
#include "blaze/epilogue/tile/arch35/situ.h"
#include "blaze/epilogue/tile/arch35/situ_mx_scale_layout.h"

template <bool HasLinearBeta>
void InstantiateSitu(bfloat16_t* gate, bfloat16_t* up, bfloat16_t* result, uint16_t rows,
                     uint16_t cols, uint16_t alignedCols)
{
    Blaze::Epilogue::Tile::SituParams params{4.0f, 0.25f, 25.0f, 0.04f};
    Blaze::Epilogue::Tile::SituBf16<HasLinearBeta>{}(gate, up, result, rows, cols, alignedCols, params);
}

template void InstantiateSitu<false>(bfloat16_t*, bfloat16_t*, bfloat16_t*, uint16_t, uint16_t, uint16_t);
template void InstantiateSitu<true>(bfloat16_t*, bfloat16_t*, bfloat16_t*, uint16_t, uint16_t, uint16_t);

void InstantiateScalePadding(int8_t* buffer, uint16_t rows)
{
    Blaze::Epilogue::Tile::InitializeSituMxScalePadding(buffer, rows, 32U, 2U);
}

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include <gtest/gtest.h>

#include "optim/muon_bmm_scale_add/op_host/op_tiling/arch35/muon_bmm_scale_add_tiling.h"

using optiling::muon_bmm_scale_add::DecodeAsw;
using optiling::muon_bmm_scale_add::GetAswWindowLen;
using optiling::muon_bmm_scale_add::MuonBmmScaleAddAswCoord;

TEST(MuonBmmScaleAddTiling, AswWindowUsesLargestFactorBelowRoot)
{
    EXPECT_EQ(GetAswWindowLen(1), 1U);
    EXPECT_EQ(GetAswWindowLen(8), 2U);
    EXPECT_EQ(GetAswWindowLen(32), 4U);
    EXPECT_EQ(GetAswWindowLen(36), 6U);
}

TEST(MuonBmmScaleAddTiling, AswDecodeCoversEachMatrixBlockOnce)
{
    constexpr uint32_t mBlocks = 5;
    constexpr uint32_t nBlocks = 3;
    constexpr uint32_t window = 4;
    bool seen[mBlocks][nBlocks] = {};
    for (uint64_t index = 0; index < static_cast<uint64_t>(mBlocks) * nBlocks; ++index) {
        MuonBmmScaleAddAswCoord coord{};
        ASSERT_TRUE(DecodeAsw(index, mBlocks, nBlocks, window, coord));
        ASSERT_LT(coord.mIndex, mBlocks);
        ASSERT_LT(coord.nIndex, nBlocks);
        EXPECT_FALSE(seen[coord.mIndex][coord.nIndex]);
        seen[coord.mIndex][coord.nIndex] = true;
    }
    for (uint32_t m = 0; m < mBlocks; ++m) {
        for (uint32_t n = 0; n < nBlocks; ++n) {
            EXPECT_TRUE(seen[m][n]);
        }
    }
}

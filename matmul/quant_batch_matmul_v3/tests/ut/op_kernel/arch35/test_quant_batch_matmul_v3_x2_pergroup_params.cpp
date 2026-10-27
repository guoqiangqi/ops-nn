/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>

// The production bridge is compiled only for 5102. These tests construct its
// metadata without launching MMAD, DMA, or hardware synchronization.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#include "arch35/qbmm_x2_pergroup.h"

namespace {
using Cmct::Gemm::X2PerGroupLoadMode;

template <class BType, bool TransB, X2PerGroupLoadMode LoadMode>
void CheckComponentParams()
{
    using WeightTraits = Cmct::Gemm::X2PerGroupWeightTraits<BType>;
    using Mmad = Cmct::Gemm::Block::BlockMmadX2PerGroup<WeightTraits, TransB, LoadMode>;
    using Kernel = Cmct::Gemm::Kernel::QuantMmBatchX2PerGroup<
        Cmct::Gemm::MatmulShape, Mmad, Cmct::Gemm::Block::BlockEpilogueX2PerGroup,
        Cmct::Gemm::X2PerGroupFixedTileWindowScheduler>;
    SCOPED_TRACE(static_cast<int>(LoadMode));
    SCOPED_TRACE(TransB);
    SCOPED_TRACE(WeightTraits::ELEMENTS_PER_BYTE);
    uint8_t a = 0, b = 0, scale = 0, bias = 0, output = 0;
    auto aAddr = reinterpret_cast<GM_ADDR>(&a);
    auto bAddr = reinterpret_cast<GM_ADDR>(&b);
    auto scaleAddr = reinterpret_cast<GM_ADDR>(&scale);
    auto outAddr = reinterpret_cast<GM_ADDR>(&output);
    DequantBmm::QuantBatchMatmulV3BasicAPITilingData data{};
    auto& mm = data.matmulTiling;
    mm.m = 97; mm.n = 80; mm.k = 513;
    mm.baseM = 64; mm.baseN = 64; mm.baseK = 64;
    mm.kAL1 = 256; mm.kBL1 = 384;
    auto& batch = data.params;
    batch.batchA1 = 2; batch.batchA2 = 1; batch.batchA3 = 1; batch.batchA4 = 1;
    batch.batchB1 = 1; batch.batchB2 = 1; batch.batchB3 = 1; batch.batchB4 = 1;
    batch.batchC1 = 2; batch.batchC2 = 1; batch.batchC3 = 1; batch.batchC4 = 1;
    batch.batchC = 2; batch.groupSizeK = 128; batch.biasThreeDim = 1;
    for (uint8_t l0cBuffers : {uint8_t{1}, uint8_t{2}}) {
        mm.dbL0C = l0cBuffers;
        for (bool hasBias : {false, true}) {
            auto biasAddr = hasBias ? reinterpret_cast<GM_ADDR>(&bias) : nullptr;
            const auto params = QuantBatchMatmulV3::MakeX2PerGroupCmctTiling<Kernel>(
                aAddr, bAddr, scaleAddr, biasAddr, outAddr, data);
            EXPECT_EQ(params.problemShape.m, 97);
            EXPECT_EQ(params.problemShape.n, 80);
            EXPECT_EQ(params.problemShape.k, 513);
            EXPECT_EQ(params.problemShape.b, 2);
            EXPECT_EQ(params.mmadParams.aGmAddr, aAddr);
            EXPECT_EQ(params.mmadParams.bGmAddr, bAddr);
            EXPECT_EQ(params.mmadParams.scaleGmAddr, scaleAddr);
            EXPECT_EQ(params.mmadParams.m, 97UL);
            EXPECT_EQ(params.mmadParams.n, 80UL);
            EXPECT_EQ(params.mmadParams.k, 513UL);
            EXPECT_EQ(params.mmadParams.baseM, 64U);
            EXPECT_EQ(params.mmadParams.baseN, 64U);
            EXPECT_EQ(params.mmadParams.baseK, 64U);
            EXPECT_EQ(params.mmadParams.l1Params.kAL1, 256U);
            EXPECT_EQ(params.mmadParams.l1Params.kBL1, 384U);
            EXPECT_EQ(params.mmadParams.l1Params.groupSizeK, 128UL);
            EXPECT_EQ(params.mmadParams.dbL0C, l0cBuffers);
            EXPECT_EQ(params.epilogueParams.outGmAddr, outAddr);
            EXPECT_EQ(params.epilogueParams.biasGmAddr, biasAddr);
            EXPECT_EQ(params.epilogueParams.biasThreeDim, 1U);
            EXPECT_EQ(params.epilogueParams.pairReduction, l0cBuffers == 2U);
            EXPECT_EQ(params.groupParams.pairReduction, params.epilogueParams.pairReduction);
            EXPECT_EQ(params.groupParams.l0cBufferCount, l0cBuffers);
            EXPECT_EQ(params.groupParams.groupSizeK, 128UL);
            EXPECT_EQ(params.schParams.batch.batchA1, 2UL);
            EXPECT_EQ(params.schParams.batch.batchB1, 1UL);
            EXPECT_EQ(params.schParams.batch.batchC1, 2UL);
            EXPECT_EQ(params.schParams.aFullLoad, LoadMode == X2PerGroupLoadMode::A_FULL_LOAD);
            EXPECT_EQ(params.schParams.bFullLoad, LoadMode == X2PerGroupLoadMode::B_FULL_LOAD);
            EXPECT_EQ(params.schParams.fullKLoad, LoadMode != X2PerGroupLoadMode::STREAMING);
            EXPECT_EQ(params.schParams.broadcastReuse, LoadMode == X2PerGroupLoadMode::BROADCAST_REUSE);
            // Fixed values from the prior bridge/Block contract for this K-tail case.
            const bool streaming = LoadMode == X2PerGroupLoadMode::STREAMING;
            const uint64_t expectedABytes = streaming ? 16384UL :
                (LoadMode == X2PerGroupLoadMode::B_FULL_LOAD ? 60928UL : 34816UL);
            const uint64_t expectedBBytes = WeightTraits::ELEMENTS_PER_BYTE == 2UL ?
                (streaming ? 14848UL : 20992UL) : (streaming ? 27136UL : 37376UL);
            EXPECT_EQ(params.schParams.aPanelBytes, expectedABytes);
            EXPECT_EQ(params.schParams.bPanelBytes, expectedBBytes);
        }
    }
}

template <class BType, bool TransB>
void CheckLoadingModes()
{
    CheckComponentParams<BType, TransB, X2PerGroupLoadMode::STREAMING>();
    CheckComponentParams<BType, TransB, X2PerGroupLoadMode::FULL_K>();
    CheckComponentParams<BType, TransB, X2PerGroupLoadMode::A_FULL_LOAD>();
    CheckComponentParams<BType, TransB, X2PerGroupLoadMode::B_FULL_LOAD>();
    CheckComponentParams<BType, TransB, X2PerGroupLoadMode::BROADCAST_REUSE>();
}

TEST(X2PerGroupComponentParams, PreservesBridgeContract)
{
    CheckLoadingModes<int8_t, false>();
    CheckLoadingModes<int8_t, true>();
    CheckLoadingModes<AscendC::int4b_t, false>();
    CheckLoadingModes<AscendC::int4b_t, true>();
}

template <bool SlidingWindow>
void CheckSchedulerNoWork(bool emptyOutput)
{
    using Scheduler = Cmct::Gemm::Block::BlockSchedulerX2PerGroup<Cmct::Gemm::MatmulShape, SlidingWindow>;
    const X2PerGroupLoadMode modes[] = {
        X2PerGroupLoadMode::STREAMING, X2PerGroupLoadMode::FULL_K, X2PerGroupLoadMode::A_FULL_LOAD,
        X2PerGroupLoadMode::B_FULL_LOAD, X2PerGroupLoadMode::BROADCAST_REUSE};
    for (auto mode : modes) {
        const uint32_t combinations = emptyOutput ? 7U : 3U;
        for (uint32_t mask = 1U; mask <= combinations; ++mask) {
            SCOPED_TRACE(SlidingWindow);
            SCOPED_TRACE(static_cast<int>(mode));
            SCOPED_TRACE(mask);
            Cmct::Gemm::MatmulShape shape{97, 80, 513, 1};
            typename Scheduler::Params params{};
            params.baseM = 64;
            params.baseN = 64;
            if (emptyOutput) {
                shape.m = (mask & 1U) != 0U ? 0 : shape.m;
                shape.n = (mask & 2U) != 0U ? 0 : shape.n;
                shape.b = (mask & 4U) != 0U ? 0 : shape.b;
                params.batch.batchA1 = shape.b;
                params.batch.batchC1 = shape.b;
            } else {
                params.baseM = (mask & 1U) != 0U ? 0U : params.baseM;
                params.baseN = (mask & 2U) != 0U ? 0U : params.baseN;
            }
            params.fullKLoad = mode != X2PerGroupLoadMode::STREAMING;
            params.aFullLoad = mode == X2PerGroupLoadMode::A_FULL_LOAD;
            params.bFullLoad = mode == X2PerGroupLoadMode::B_FULL_LOAD;
            params.broadcastReuse = mode == X2PerGroupLoadMode::BROADCAST_REUSE;
            Scheduler scheduler(shape, params);
            EXPECT_EQ(scheduler.GetTotalCnt(), 0UL);
            Cmct::Gemm::QbmmX2PerGroupTile tile{11, 12, 13, 14, 15, 16, 17};
            EXPECT_FALSE(scheduler.GetTile(tile));
            EXPECT_FALSE(scheduler.GetTile(tile));
            EXPECT_EQ(tile.batchA, 11UL);
            EXPECT_EQ(tile.batchB, 12UL);
            EXPECT_EQ(tile.batchC, 13UL);
            EXPECT_EQ(tile.mOffset, 14UL);
            EXPECT_EQ(tile.nOffset, 15UL);
            EXPECT_EQ(tile.actualM, 16U);
            EXPECT_EQ(tile.actualN, 17U);
        }
    }
}

TEST(X2PerGroupScheduler, EmptyOutputsHaveNoWorkInEveryMode)
{
    CheckSchedulerNoWork<false>(true);
    CheckSchedulerNoWork<true>(true);
}

TEST(X2PerGroupScheduler, ZeroTileSizesHaveNoWorkInEveryMode)
{
    CheckSchedulerNoWork<false>(false);
    CheckSchedulerNoWork<true>(false);
}

TEST(X2PerGroupScheduler, SharedWindowTraversalCoversMergedTailAndReversesOddWindows)
{
    uint8_t visited[13][3]{};
    for (int64_t tile = 0; tile < 39; ++tile) {
        int64_t m = 0, n = 0;
        Cmct::Gemm::Block::GetMWindowTileIndex<int64_t>(tile, 3, 4, 2, 5, m, n);
        ASSERT_GE(m, 0);
        ASSERT_LT(m, 13);
        ASSERT_GE(n, 0);
        ASSERT_LT(n, 3);
        EXPECT_EQ(++visited[m][n], 1U);
        uint64_t unsignedM = 0, unsignedN = 0;
        Cmct::Gemm::Block::GetMWindowTileIndex<uint64_t>(tile, 3, 4, 2, 5, unsignedM, unsignedN);
        EXPECT_EQ(unsignedM, static_cast<uint64_t>(m));
        EXPECT_EQ(unsignedN, static_cast<uint64_t>(n));
        if (tile == 12) { EXPECT_EQ(m, 4); EXPECT_EQ(n, 2); }
        if (tile == 23) { EXPECT_EQ(m, 7); EXPECT_EQ(n, 0); }
        if (tile == 24) { EXPECT_EQ(m, 8); EXPECT_EQ(n, 0); }
        if (tile == 38) { EXPECT_EQ(m, 12); EXPECT_EQ(n, 2); }
    }
}
} // namespace
#endif

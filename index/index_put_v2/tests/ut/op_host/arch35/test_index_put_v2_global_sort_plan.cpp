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
#include "../../../../common/index_put_v2_global_sort_plan.h"
using IndexPutV2::IndexPutV2GlobalSortTilingData;
using namespace IndexPutV2::GlobalSortPlan;
TEST(IndexPutV2GlobalSortPlan, MiddleAxisValuesLayout)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({3, 43, 5}, {3, 7, 11, 5}, {0, 1, 0}, {{7, 11}}, 4, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 77);
    EXPECT_EQ(td.a, 15);
    EXPECT_EQ(td.indexedValueStride, 5);
    EXPECT_EQ(td.sliceValueStride[0], 385);
    EXPECT_EQ(td.sliceValueStride[1], 1);
    EXPECT_EQ(td.sliceSelfStride[0], 215);
    EXPECT_EQ(td.indexedSelfStride[0], 5);
}
TEST(IndexPutV2GlobalSortPlan, SeparatedAxesValuesLayout)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({2, 13, 3, 17, 2}, {11, 13, 2, 3, 2}, {0, 1, 0, 1, 0}, {{11, 13}, {11, 13}}, 2, td),
              Status::SUPPORTED);
    EXPECT_EQ(td.m, 143);
    EXPECT_EQ(td.a, 12);
    EXPECT_EQ(td.indexedValueStride, 12);
    EXPECT_EQ(td.sliceValueStride[0], 6);
    EXPECT_EQ(td.sliceValueStride[1], 2);
}
TEST(IndexPutV2GlobalSortPlan, WidthsAreIndependentOfIndexDtype)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({INT64_C(2147483649)}, {1}, {1}, {{1}}, 1, td), Status::SUPPORTED);
    EXPECT_EQ(td.keyBytes, 8);
    EXPECT_EQ(td.permBytes, 4);
    ASSERT_EQ(Metadata({2}, {INT64_C(1073741824)}, {1}, {{INT64_C(1073741824)}}, 1, td), Status::SUPPORTED);
    EXPECT_EQ(td.keyBytes, 4);
    EXPECT_EQ(td.permBytes, 4);
    ASSERT_EQ(Metadata({2}, {INT64_C(1073741825)}, {1}, {{INT64_C(1073741825)}}, 1, td), Status::SUPPORTED);
    EXPECT_EQ(td.keyBytes, 4);
    EXPECT_EQ(td.permBytes, 8);
}
TEST(IndexPutV2GlobalSortPlan, InvalidContractsAndOverflow)
{
    IndexPutV2GlobalSortTilingData td{};
    EXPECT_EQ(Metadata({2}, {1}, {2}, {{1}}, 4, td), Status::INVALID);
    EXPECT_EQ(Metadata({2, 3}, {2}, {1, 1}, {{2}, {1}}, 4, td), Status::UNSUPPORTED);
    EXPECT_EQ(Metadata({2, 3}, {2}, {1}, {{2}}, 4, td), Status::INVALID);
    EXPECT_EQ(Metadata({0}, {1}, {1}, {{1}}, 4, td), Status::INVALID);
    EXPECT_EQ(Metadata({INT64_MAX, 2}, {1, 2}, {1, 0}, {{1}}, 4, td), Status::RESOURCE_ERROR);
    EXPECT_EQ(Metadata({INT64_MAX}, {1}, {1}, {{1}}, 8, td), Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, EmptyAndScalarIndices)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({3, 5}, {0, 5}, {1, 0}, {{0}}, 4, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 0);
    EXPECT_EQ(td.selfNumel, 15);
    ASSERT_EQ(Metadata({3, 5}, {5}, {1, 0}, {{}}, 4, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 1);
    EXPECT_EQ(td.indexedValueStride, 0);
}
TEST(IndexPutV2GlobalSortPlan, AlignedWorkspaceAndResourceLimit)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({37, 33}, {127, 33}, {1, 0}, {{127}}, 2, td), Status::SUPPORTED);
    td.rows = 3;
    ASSERT_EQ(Workspace(td, 12345, true, UINT64_C(1) << 30), Status::SUPPORTED);
    EXPECT_EQ(td.edgeSlotPitch, 256);
    EXPECT_EQ(td.wsLinear % 128, 0);
    EXPECT_EQ(td.wsSorted % 128, 0);
    EXPECT_EQ(td.wsPerm % 128, 0);
    EXPECT_EQ(td.wsEdgeMeta % 128, 0);
    EXPECT_EQ(td.wsEdgeSum % 128, 0);
    EXPECT_EQ(Workspace(td, 12345, true, 1024), Status::RESOURCE_ERROR);
    ASSERT_EQ(Workspace(td, 0, false, UINT64_C(1) << 30), Status::SUPPORTED);
    EXPECT_EQ(td.edgeSlotPitch, 0);
    EXPECT_EQ(td.wsEdgeMeta, td.wsEdgeSum);
}

TEST(IndexPutV2GlobalSortPlan, V2RowOnlyPartition)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({13, 4}, {10, 4}, {1, 0}, {{10}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 10);
    EXPECT_EQ(td.cols, 1);
    ASSERT_EQ(SelectPlan(td, 4, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rowBlockFactor, 3);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    ASSERT_EQ(Metadata({13, 1}, {97, 1}, {1, 0}, {{97}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 49);
    EXPECT_EQ(td.rowBlockFactor, 2);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    ASSERT_EQ(Metadata({13, 64}, {2, 64}, {1, 0}, {{2}}, 2, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 8, 192 * 1024, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 2);
    EXPECT_EQ(td.cols, 1);
    EXPECT_EQ(td.colBlockFactor, 64);
    EXPECT_EQ(td.colTailBlockFactor, 64);
}
TEST(IndexPutV2GlobalSortPlan, V2WideSlicesStayOnRowCore)
{
    for (bool accumulate : {false, true}) {
        for (int64_t m : {1, 2, 8, 97}) {
            IndexPutV2GlobalSortTilingData td{};
            ASSERT_EQ(Metadata({13, 4097}, {m, 4097}, {1, 0}, {{m}}, 2, td), Status::SUPPORTED);
            ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, accumulate, 2, SIZE_MAX), Status::SUPPORTED);
            EXPECT_EQ(td.cols, 1);
            EXPECT_EQ(td.colBlockFactor, 4097);
            EXPECT_EQ(td.colTailBlockFactor, 4097);
            EXPECT_EQ(td.ubFactor, 1024);
            EXPECT_EQ((td.rows - 1) * td.rowBlockFactor + td.rowTailBlockFactor, m);
        }
    }
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({4, 5}, {8, 5}, {1, 0}, {{8}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 3, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 3);
    EXPECT_EQ(td.rowBlockFactor, 3);
    EXPECT_EQ(td.rowTailBlockFactor, 2);
    EXPECT_EQ(td.edgeSlotPitch, 128);
}
TEST(IndexPutV2GlobalSortPlan, TileSearchAndResourceFailure)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({13, 4097}, {65537, 4097}, {1, 0}, {{65537}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.indicesFactor, 256);
    EXPECT_EQ(td.ubFactor, 1024);
    ASSERT_EQ(SelectPlan(td, 56, 128, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_LE(Phase3UbBytes(td.indicesFactor, td.ubFactor, td.keyBytes, td.permBytes, 4), 128);
    EXPECT_EQ(SelectPlan(td, 56, 127, 0, true, 4, SIZE_MAX), Status::RESOURCE_ERROR);
    EXPECT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, 1), Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, NoUnconditionalSnapshotOrEightGiBLimit)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({1, 2147483649LL}, {1, 2147483649LL}, {1, 0}, {{1}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(Workspace(td, 0, false, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.userWorkspaceBytes, 384);
    ASSERT_EQ(Workspace(td, 9ULL << 30, false, SIZE_MAX), Status::SUPPORTED);
    EXPECT_GT(td.userWorkspaceBytes, 8ULL << 30);
}
TEST(IndexPutV2GlobalSortPlan, ApiBroadcastPreflight)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(BroadcastMetadata({5, 3, 7}, {}, {1, 0, 1}, {{2, 1}, {1, 3}}, 4, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 6);
    EXPECT_EQ(td.a, 3);
    EXPECT_EQ(td.valueNumel, 18);
    EXPECT_EQ(BroadcastMetadata({5, 3, 7}, {4}, {1, 0, 1}, {{2, 1}, {1, 3}}, 4, td), Status::INVALID);
    EXPECT_EQ(BroadcastMetadata({5, 3}, {}, {1, 1}, {{2}, {3}}, 4, td), Status::INVALID);
    EXPECT_EQ(BroadcastMetadata({0}, {1}, {1}, {{1}}, 4, td), Status::INVALID);
}
TEST(IndexPutV2GlobalSortPlan, SortFailureAndEmptyResources)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({13, 4}, {10, 4}, {1, 0}, {{10}}, 4, td), Status::SUPPORTED);
    uint32_t blocks = 0;
    uint64_t local = 0;
    auto failure = [](auto...) {
        SortLib::SortTilingResult r{};
        r.errCode = 1;
        return r;
    };
    EXPECT_EQ(Resources(td, 56, 192 * 1024, 16 << 20, true, 4, blocks, local, failure), Status::RESOURCE_ERROR);
    EXPECT_EQ(Resources(td, 56, 32768, 16 << 20, true, 4, blocks, local, failure), Status::RESOURCE_ERROR);
    auto shortSort = [](auto...) {
        SortLib::SortTilingResult r{};
        r.numTileData = 1;
        r.tileCount = 1;
        return r;
    };
    EXPECT_EQ(Resources(td, 56, 192 * 1024, 16 << 20, true, 4, blocks, local, shortSort), Status::RESOURCE_ERROR);
    ASSERT_EQ(Metadata({13, 4}, {0, 4}, {1, 0}, {{0}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(Resources(td, 56, 192 * 1024, 16 << 20, true, 4, blocks, local, failure), Status::SUPPORTED);
    EXPECT_EQ(blocks, 1);
    EXPECT_EQ(local, 1536);
}
TEST(IndexPutV2GlobalSortPlan, LargeSortAvoidsNarrowedSingleCoreBuffers)
{
    auto result = SortLib::SortTilingCompute(1073741825LL, 56, 192 * 1024, 4, 8, false, ge::DT_INT32);
    ASSERT_EQ(result.errCode, 0);
    EXPECT_EQ(result.isSingleCore, 0);
    EXPECT_GE(uint64_t(result.tileCount) * result.numTileData, 1073741825ULL);
    EXPECT_GT(result.workspaceBytes, 8LL << 30);
    result = SortLib::SortTilingCompute(INT64_MAX, 56, 192 * 1024, 8, 8, false, ge::DT_INT64);
    EXPECT_NE(result.errCode, 0);
}

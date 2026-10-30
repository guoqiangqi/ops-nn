/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <limits>
#include "gtest/gtest.h"
#include "../../../common/scatter_reduce_workspace_policy.h"

using ScatterReduceWorkspace::GetTileColumns;

TEST(ScatterReduceWorkspace, FixedGraphInt64)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 8, 40), 6U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 8, 48), 7U);
}

TEST(ScatterReduceWorkspace, Int32Indices)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 4, 40), 6U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 4, 48), 8U);
}

TEST(ScatterReduceWorkspace, TailColumns)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 65, 8, 40), 6U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 63, 8, 40), 6U);
}

TEST(ScatterReduceWorkspace, Threshold)
{
    EXPECT_EQ(GetTileColumns(65536, 131071, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 131072, 64, 8, 40), 6U);
}

TEST(ScatterReduceWorkspace, SmallInputs)
{
    EXPECT_EQ(GetTileColumns(1024, 4096, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(32767, 262144, 64, 8, 40), 0U);
    EXPECT_GT(GetTileColumns(32768, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(16384, 65536, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 1, 8, 40), 0U);
}

TEST(ScatterReduceWorkspace, EmptyAndInvalidDimensions)
{
    EXPECT_EQ(GetTileColumns(0, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 0, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(-1, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, -1, 8, 40), 0U);
}

TEST(ScatterReduceWorkspace, InvalidPlatformAndIndexSize)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 8, 0), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 2, 40), 0U);
}

TEST(ScatterReduceWorkspace, OffsetOverflow)
{
    const auto large = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(GetTileColumns(large, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, large, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, large, 8, 40), 0U);
}

TEST(ScatterReduceWorkspace, BoundTileCountAndMinimumMemory)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 1024, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 8388608, 64, 8, 40), 0U);
}

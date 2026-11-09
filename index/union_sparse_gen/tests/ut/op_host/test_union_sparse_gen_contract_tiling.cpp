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
#include <limits>
#include "../../../op_host/union_sparse_gen_contract.h"

namespace {
using namespace UnionSparseGenContract;

TEST(UnionSparseGenContract, CapacityIncludesVirtualTailWithoutEviction)
{
    int64_t capacity = 0;
    ASSERT_TRUE(Capacity(16, 8, 1024, 0, capacity));
    EXPECT_EQ(capacity, 128);
    ASSERT_TRUE(Capacity(16, 8, 1024, 1, capacity));
    EXPECT_EQ(capacity, 136);
    ASSERT_TRUE(Capacity(512, 8, 33, 1, capacity));
    EXPECT_EQ(capacity, 33);
}

TEST(UnionSparseGenContract, CapacityRejectsInvalidAndOverflowingBounds)
{
    int64_t capacity = 0;
    const int64_t maximum = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(Capacity(maximum, 8, 128, 1, capacity));
    EXPECT_FALSE(Capacity(maximum / 8, 8, 128, 1, capacity));
    EXPECT_TRUE(Capacity(maximum / 8 - 1, 8, 128, 1, capacity));
    EXPECT_FALSE(Capacity(16, 8, int64_t(std::numeric_limits<int32_t>::max()) + 1, 0, capacity));
    EXPECT_FALSE(Capacity(0, 8, 128, 0, capacity));
    EXPECT_FALSE(Capacity(16, 4, 128, 0, capacity));
    EXPECT_FALSE(Capacity(16, 8, 128, 2, capacity));
}

TEST(UnionSparseGenContract, ByteExtentsAreCheckedBeforeMultiplication)
{
    const int64_t maximum = std::numeric_limits<int64_t>::max();
    EXPECT_TRUE(OutputFits(2, 0, 128, 128));
    EXPECT_TRUE(InputFits(2, 45, 513));
    EXPECT_FALSE(InputFits(2, maximum / 4, 2));
    EXPECT_TRUE(OutputFits(1, maximum / 4, 1, 1));
    EXPECT_FALSE(OutputFits(1, maximum / 4 + 1, 1, 1));
    EXPECT_FALSE(OutputFits(1, 1, maximum / 4, 128));
    EXPECT_FALSE(OutputFits(1, -1, 128, 4));
}
} // namespace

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
#include "../../../op_host/union_sparse_gen_geometry.h"

namespace {
using namespace UnionSparseGenGeometry;
TEST(UnionSparseGenGeometry, AutomaticUpperBoundIncludesUnalignedRequests)
{
    Result r{};
    ASSERT_TRUE(Resolve(18, 3, 2, 8, -1, -1, r));
    EXPECT_EQ(r.groups, 4);
    EXPECT_EQ(r.capacity, 24);
    ASSERT_TRUE(Resolve(32, 3, 2, 8, 0, 0, r));
    EXPECT_EQ(r.groups, 5); // Actual groups can be four; the fifth must be empty.
    ASSERT_TRUE(Resolve(0, 3, 3, 8, 0, 0, r));
    EXPECT_EQ(r.groups, 2); // Empty requests also have shape-only padding.
}
TEST(UnionSparseGenGeometry, ExplicitAttributesAreIndependent)
{
    Result r{};
    ASSERT_TRUE(Resolve(18, 3, 2, 8, 9, 64, r));
    EXPECT_EQ(r.groups, 9);
    EXPECT_EQ(r.capacity, 64);
    ASSERT_TRUE(Resolve(18, 3, 2, 8, 9, 0, r));
    EXPECT_EQ(r.capacity, 24);
    ASSERT_TRUE(Resolve(18, 3, 2, 8, 0, 64, r));
    EXPECT_EQ(r.groups, 4);
}
TEST(UnionSparseGenGeometry, ArithmeticOverflowIsRejected)
{
    Result r{};
    const auto m = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(Resolve(m, 1, 1, 8, 0, 0, r));
    EXPECT_FALSE(Resolve(0, m, 0, 8, 0, 0, r));
    EXPECT_FALSE(Resolve(0, 1, m, 8, 0, 0, r));
    EXPECT_FALSE(Resolve(-1, 1, 1, 8, 0, 0, r));
    EXPECT_TRUE(Resolve(0, 1, 0, 8, 0, 0, r));
    EXPECT_EQ(r.groups, 0);
}
} // namespace

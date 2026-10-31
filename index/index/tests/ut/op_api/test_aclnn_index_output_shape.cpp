/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_index.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
TEST(IndexIntegerOutputShape, RejectsTruncatedOversizedAndWrongEmptyOutputs)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    for (const auto indexType : {ACL_INT32, ACL_INT64}) {
        auto self = TensorDesc({6, 4}, ACL_FLOAT, ACL_FORMAT_ND);
        auto index = TensorDesc({3}, indexType, ACL_FORMAT_ND).ValueRange(0, 3);
        auto indices = TensorListDesc({index});
        for (const auto& shape : std::vector<std::vector<int64_t>>{{0, 4}, {1, 4}, {6, 4}, {3, 5}, {3, 4}}) {
            auto out = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnIndex, INPUT(self, indices), OUTPUT(out));
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize),
                      shape == std::vector<int64_t>({3, 4}) ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST(IndexIntegerOutputShape, EmptyUnindexedDimensionPreservesValidEmptyResult)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    auto self = TensorDesc({6, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto indices = TensorListDesc({index});
    auto out = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndex, INPUT(self, indices), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST(IndexIntegerOutputShape, NonAdjacentIndicesMoveTheirCommonShapeToTheFront)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    auto self = TensorDesc({6, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 2);
    auto absent = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto indices = TensorListDesc({index, absent, index});
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndex, INPUT(self, indices), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST(IndexIntegerOutputShape, RejectsOutputThatIgnoresIndexBroadcasting)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND950);
    auto self = TensorDesc({6, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto first = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 2);
    auto second = TensorDesc({1, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto indices = TensorListDesc({first, second});
    auto out = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndex, INPUT(self, indices), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
} // namespace

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tuple>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_index_select.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
class IndexSelectScalarOutputTest : public testing::TestWithParam<std::tuple<int64_t, bool>> {};

TEST_P(IndexSelectScalarOutputTest, ScalarInputRequiresScalarOutput)
{
    const auto [dim, scalarOutput] = GetParam();
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    auto self = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Value(std::vector<float>{2.0F});
    auto index = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(std::vector<int64_t>{0});
    const std::vector<int64_t> outputShape = scalarOutput ? std::vector<int64_t>{} : std::vector<int64_t>{1};
    auto out = TensorDesc(outputShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexSelect, INPUT(self, dim, index), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), scalarOutput ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
}

INSTANTIATE_TEST_SUITE_P(DimAliases, IndexSelectScalarOutputTest,
                         testing::Combine(testing::Values(int64_t{0}, int64_t{-1}), testing::Bool()));

TEST(IndexSelectScalarOutputControl, OneElementVectorInputKeepsVectorOutput)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    auto self = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Value(std::vector<float>{2.0F});
    auto index = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(std::vector<int64_t>{0});
    auto out = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexSelect, INPUT(self, int64_t{0}, index), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}
} // namespace

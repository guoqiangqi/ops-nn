/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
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
#include "../../../op_api/aclnn_kthvalue.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
using SingletonCase = std::tuple<std::vector<int64_t>, int64_t, bool, aclDataType>;
class KthvalueSingletonTest : public testing::TestWithParam<SingletonCase> {};

TEST_P(KthvalueSingletonTest, SupportsSingletonAxesAndBothDimensionAliases)
{
    const auto [shape, dim, keepdim, dtype] = GetParam();
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    auto expected = shape;
    const auto axis = dim < 0 ? dim + static_cast<int64_t>(shape.size()) : dim;
    if (!keepdim) {
        expected.erase(expected.begin() + axis);
    }
    auto self = TensorDesc(shape, dtype, ACL_FORMAT_ND);
    auto values = TensorDesc(expected, dtype, ACL_FORMAT_ND);
    auto indices = TensorDesc(expected, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnKthvalue, INPUT(self, int64_t{1}, dim, keepdim), OUTPUT(values, indices));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(FirstAxis, KthvalueSingletonTest,
                         testing::Combine(testing::Values(std::vector<int64_t>{1, 4}),
                                          testing::Values(int64_t{0}, int64_t{-2}), testing::Bool(),
                                          testing::Values(ACL_BF16, ACL_FLOAT16, ACL_FLOAT)));
INSTANTIATE_TEST_SUITE_P(LastAxis, KthvalueSingletonTest,
                         testing::Combine(testing::Values(std::vector<int64_t>{4, 1}),
                                          testing::Values(int64_t{1}, int64_t{-1}), testing::Bool(),
                                          testing::Values(ACL_BF16, ACL_FLOAT16, ACL_FLOAT)));
INSTANTIATE_TEST_SUITE_P(MiddleAxis, KthvalueSingletonTest,
                         testing::Combine(testing::Values(std::vector<int64_t>{2, 1, 3}),
                                          testing::Values(int64_t{1}, int64_t{-2}), testing::Bool(),
                                          testing::Values(ACL_BF16, ACL_FLOAT16, ACL_FLOAT)));

TEST(KthvalueSingletonValidation, RejectsBadKAndWrongOutputShape)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    auto self = TensorDesc({1, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto values = TensorDesc({4}, ACL_BF16, ACL_FORMAT_ND);
    auto indices = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND);
    auto badK = OP_API_UT(aclnnKthvalue, INPUT(self, int64_t{2}, int64_t{0}, false), OUTPUT(values, indices));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(badK.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    auto wrongValues = TensorDesc({3}, ACL_BF16, ACL_FORMAT_ND);
    auto wrongShape = OP_API_UT(aclnnKthvalue, INPUT(self, int64_t{1}, int64_t{0}, false),
                                OUTPUT(wrongValues, indices));
    EXPECT_EQ(wrongShape.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
} // namespace

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_scatter_add.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_scatter_add_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ScatterAdd experimental op_api SetUp" << endl; }
    static void TearDownTestCase() { cout << "ScatterAdd experimental op_api TearDown" << endl; }
};

TEST_F(l2_scatter_add_test, get_workspace_success_fp32_int32_indices)
{
    auto varDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 1, 2, 2, 3, 3, 4, 4});
    auto indicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{1, 1, 3, 0});
    auto updatesDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{0.5, 1.5, 2, 3, 4, 5, 6, 7});
    auto ut = OP_API_UT(aclnnScatterAdd, INPUT(varDesc, indicesDesc, updatesDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, get_workspace_success_int32_int64_indices)
{
    auto varDesc = TensorDesc({3, 2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{1, 1, 2, 2, 3, 3});
    auto indicesDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 2});
    auto updatesDesc = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 5, 6, 7});
    auto ut = OP_API_UT(aclnnScatterAdd, INPUT(varDesc, indicesDesc, updatesDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, empty_indices_success)
{
    auto varDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterAdd, INPUT(varDesc, indicesDesc, updatesDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, null_input_failed)
{
    auto varDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({1, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;

    auto nullVar = OP_API_UT(aclnnScatterAdd, INPUT(nullptr, indicesDesc, updatesDesc), OUTPUT());
    EXPECT_EQ(nullVar.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullIndices = OP_API_UT(aclnnScatterAdd, INPUT(varDesc, nullptr, updatesDesc), OUTPUT());
    EXPECT_EQ(nullIndices.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullUpdates = OP_API_UT(aclnnScatterAdd, INPUT(varDesc, indicesDesc, nullptr), OUTPUT());
    EXPECT_EQ(nullUpdates.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scatter_add_test, dtype_mismatch_failed)
{
    auto varDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({1, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterAdd, INPUT(varDesc, indicesDesc, updatesDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_add_test, shape_mismatch_failed)
{
    auto varDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterAdd, INPUT(varDesc, indicesDesc, updatesDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

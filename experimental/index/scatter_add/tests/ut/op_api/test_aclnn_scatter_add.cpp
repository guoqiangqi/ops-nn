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
#include "../../../op_host/op_api/aclnn_scatter_add.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

static aclnnStatus ScatterAddUtGetWorkspaceSize(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                                                aclTensor* out, int64_t dim, uint64_t* workspaceSize,
                                                aclOpExecutor** executor)
{
    return aclnnScatterAddGetWorkspaceSize(self, dim, index, src, out, workspaceSize, executor);
}

static aclnnStatus ScatterAddUt(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnScatterAdd(workspace, workspaceSize, executor, stream);
}

class l2_scatter_add_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ScatterAdd experimental op_api SetUp" << endl; }
    static void TearDownTestCase() { cout << "ScatterAdd experimental op_api TearDown" << endl; }
};

TEST_F(l2_scatter_add_test, get_workspace_success_fp32_int32_indices)
{
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 1, 2, 2, 3, 3, 4, 4});
    auto indexDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{1, 1, 3, 0});
    auto srcDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{0.5, 1.5, 2, 3, 4, 5, 6, 7});
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, get_workspace_success_int32_int64_indices)
{
    auto selfDesc = TensorDesc({3, 2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{1, 1, 2, 2, 3, 3});
    auto indexDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 2});
    auto srcDesc = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 5, 6, 7});
    auto outDesc = TensorDesc({3, 2}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, get_workspace_success_dim1)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
    auto indexDesc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 2, 1, 3, 1, 1});
    auto srcDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{10, 20, 30, 40, 50, 60});
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 1);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, get_workspace_success_negative_dim)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
    auto indexDesc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 2, 1, 3, 1, 1});
    auto srcDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{10, 20, 30, 40, 50, 60});
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), -1);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, empty_indices_success)
{
    auto selfDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_scatter_add_test, self_empty_with_non_empty_index_failed)
{
    auto selfDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({1, 2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 0});
    auto srcDesc = TensorDesc({1, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2});
    auto outDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_add_test, null_input_failed)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({1, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;

    auto nullSelf = OP_API_UT(ScatterAddUt, INPUT(nullptr, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    EXPECT_EQ(nullSelf.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullIndex = OP_API_UT(ScatterAddUt, INPUT(selfDesc, nullptr, srcDesc), OUTPUT(outDesc), 0);
    EXPECT_EQ(nullIndex.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullSrc = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, nullptr), OUTPUT(outDesc), 0);
    EXPECT_EQ(nullSrc.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto nullOut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(nullptr), 0);
    EXPECT_EQ(nullOut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scatter_add_test, dtype_mismatch_failed)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({1, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_add_test, index_dtype_invalid_failed)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_add_test, out_dtype_mismatch_failed)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_add_test, shape_mismatch_failed)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_add_test, out_shape_mismatch_failed)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 0);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_add_test, dim_out_of_range_failed)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto srcDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tooLargeDim = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), 2);
    auto tooSmallDim = OP_API_UT(ScatterAddUt, INPUT(selfDesc, indexDesc, srcDesc), OUTPUT(outDesc), -3);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(tooLargeDim.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(tooSmallDim.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

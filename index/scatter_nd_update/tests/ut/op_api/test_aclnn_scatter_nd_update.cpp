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
#include <array>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_scatter_nd_update.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_scatter_nd_update_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ScatterNdUpdate Test Setup" << endl; }
    static void TearDownTestCase() { cout << "ScatterNdUpdate Test TearDown" << endl; }
};

TEST_F(l2_scatter_nd_update_test, case_1)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
}

// 空tensor
TEST_F(l2_scatter_nd_update_test, case_2)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// checkNotNull self index src
TEST_F(l2_scatter_nd_update_test, case_3)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(nullptr, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, nullptr, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut2.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, nullptr), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut3.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid for self and src
TEST_F(l2_scatter_nd_update_test, case_5)
{
    vector<aclDataType> ValidList = {ACL_FLOAT, ACL_FLOAT16, ACL_BOOL, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtypeValid for index
TEST_F(l2_scatter_nd_update_test, case_6)
{
    vector<aclDataType> ValidList = {ACL_INT32, ACL_INT64, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtype different dtype of input
TEST_F(l2_scatter_nd_update_test, case_7)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 910B
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_8)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
}

// 空tensor
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_9)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// checkNotNull self index src
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_10)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(nullptr, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, nullptr, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut2.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, nullptr), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut3.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid for self and src
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_12)
{
    vector<aclDataType> ValidList = {ACL_FLOAT, ACL_FLOAT16, ACL_BOOL, ACL_BF16, ACL_INT64, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtypeValid for index
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_13)
{
    vector<aclDataType> ValidList = {ACL_INT32, ACL_INT64, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtype different dtype of input
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_14)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// arch22 view: var.stride[0] 大于连续期望，indexDim=1，indices=int32
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_view_stride0_indexdim1_int32)
{
    // view shape {3, 4}，contiguous stride[0]=4，这里 stride[0]=8 来自更大 storage 的窄视
    auto varRef_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND, {8, 1}, 0, {6, 4}).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// arch22 view: indexDim=2，indices=int64
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_view_stride0_indexdim2_int64)
{
    // view shape {3, 4, 5}，contiguous stride[0]=20，这里 stride[0]=40
    auto varRef_desc = TensorDesc({3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND, {40, 5, 1}, 0, {6, 4, 5}).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// updates.shape must equal indices.shape[:-1] + varRef.shape[a:].
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_updates_too_large)
{
    auto varRef_desc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 1}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({19}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_updates_too_small)
{
    auto varRef_desc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 1}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// The index depth must not exceed varRef.rank.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_index_depth_exceeds_rank)
{
    auto varRef_desc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// An index depth equal to varRef.rank is the inclusive upper boundary.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_index_depth_equals_rank)
{
    auto varRef_desc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 1}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Rank can match while the trailing dimensions still disagree.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_trailing_dim_mismatch)
{
    auto varRef_desc = TensorDesc({4, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({3, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Rank can match while the batch dimensions still disagree.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_batch_dim_mismatch)
{
    auto varRef_desc = TensorDesc({4, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_valid_batch_and_trailing_dims)
{
    auto varRef_desc = TensorDesc({4, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({3, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// indices last dim is limited to 7 even when varRef has enough dimensions.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_index_depth_exceeds_max)
{
    auto varRef_desc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({1, 8}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_index_depth_max_boundary)
{
    auto varRef_desc = TensorDesc({2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 7}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// updates rank must be indices.rank - 1 + varRef.rank - a.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_updates_rank_mismatch)
{
    auto varRef_desc = TensorDesc({4, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 2}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({3, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// A one-dimensional indices tensor describes a single update with index depth 1,
// so a scalar updates tensor is the valid shape.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_one_dim_indices)
{
    auto varRef_desc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Empty updates with non-empty indices is not a no-op: the update count is taken
// from indices, so the empty updates shape must be rejected.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_empty_updates_with_indices)
{
    auto varRef_desc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({3, 1}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// An empty varRef still has to satisfy the index-depth bound.
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_shape_empty_varref_index_depth_exceeds_rank)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({2, 5}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

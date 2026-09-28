/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_masked_scatter_v2.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

class l2_masked_scatter_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_masked_scatter_v2_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_masked_scatter_v2_test TearDown" << std::endl; }
};

// 入参 nullptr
TEST_F(l2_masked_scatter_v2_test, case_self_nullptr)
{
    auto self_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({4, 8}, ACL_BOOL, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(nullptr, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, nullptr, updates_desc), OUTPUT(out_desc));
    EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(nullptr));
    EXPECT_EQ(ut3.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

// mask dtype 必须 bool
TEST_F(l2_masked_scatter_v2_test, case_mask_dtype_invalid)
{
    auto self_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({4, 8}, ACL_INT8, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// x/updates/out dtype 必须一致
TEST_F(l2_masked_scatter_v2_test, case_dtype_mismatch)
{
    auto self_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({4, 8}, ACL_BOOL, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// mask 不可广播（维度不匹配且不为 1）
TEST_F(l2_masked_scatter_v2_test, case_mask_not_broadcastable)
{
    auto self_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({4, 6}, ACL_BOOL, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// mask rank 大于 x rank
TEST_F(l2_masked_scatter_v2_test, case_mask_rank_gt_x)
{
    auto self_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({4, 8, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// 合法：同 shape
TEST_F(l2_masked_scatter_v2_test, case_same_shape_success)
{
    auto self_desc = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({1024, 4096}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 2);
    auto updates_desc = TensorDesc({100}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// 合法：dim-first 广播（mask=[1, D]）
TEST_F(l2_masked_scatter_v2_test, case_dim_first_broadcast_success)
{
    auto self_desc = TensorDesc({64, 2048}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({1, 2048}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 2);
    auto updates_desc = TensorDesc({100}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({64, 2048}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// 合法：0 元素张量
TEST_F(l2_masked_scatter_v2_test, case_zero_elem)
{
    auto self_desc = TensorDesc({0, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({0, 8}, ACL_BOOL, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_desc = TensorDesc({0, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatterV2, INPUT(self_desc, mask_desc, updates_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "../../../op_api/aclnn_masked_scatter.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_masked_scatter_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "masked_scatter_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "masked_scatter_test TearDown" << endl;
    }
};

TEST_F(l2_masked_scatter_test, null_x)
{
    auto mask = TensorDesc({8}, ACL_BOOL, ACL_FORMAT_ND);
    auto updates = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatter, INPUT((aclTensor*)nullptr, mask, updates), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_masked_scatter_test, null_mask)
{
    auto x = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto updates = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatter, INPUT(x, (aclTensor*)nullptr, updates), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_masked_scatter_test, null_updates)
{
    auto x = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask = TensorDesc({8}, ACL_BOOL, ACL_FORMAT_ND);
    auto out = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatter, INPUT(x, mask, (aclTensor*)nullptr), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_masked_scatter_test, null_out)
{
    auto x = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mask = TensorDesc({8}, ACL_BOOL, ACL_FORMAT_ND);
    auto updates = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMaskedScatter, INPUT(x, mask, updates), OUTPUT((aclTensor*)nullptr));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
}

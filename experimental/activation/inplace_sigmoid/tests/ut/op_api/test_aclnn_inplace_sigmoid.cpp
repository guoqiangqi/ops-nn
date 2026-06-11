/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_inplace_sigmoid.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

class InplaceSigmoidOpApiTest : public testing::Test {};

TEST_F(InplaceSigmoidOpApiTest, float_success)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-8, 8);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(InplaceSigmoidOpApiTest, float16_success)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-8, 8);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(InplaceSigmoidOpApiTest, bfloat16_success)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-8, 8);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(InplaceSigmoidOpApiTest, int16_success)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-8, 8);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(InplaceSigmoidOpApiTest, int8_success)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-8, 8);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(InplaceSigmoidOpApiTest, uint8_success)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 8);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(InplaceSigmoidOpApiTest, not_contiguous_success)
{
    auto selfDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-8, 8);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(InplaceSigmoidOpApiTest, empty_tensor_success)
{
    auto selfDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(InplaceSigmoidOpApiTest, nullptr_failed)
{
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(static_cast<aclTensor *>(nullptr)), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(InplaceSigmoidOpApiTest, invalid_dtype_failed)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(InplaceSigmoidOpApiTest, max_dim_failed)
{
    auto selfDesc = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceSigmoid, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_threshold.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

class l2_threshold_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "l2_threshold_test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "l2_threshold_test TearDown" << std::endl;
    }
};

TEST_F(l2_threshold_test, l2_test_null_self)
{
    auto outDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(1.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT((aclTensor*)nullptr, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_threshold_test, l2_test_null_out)
{
    auto selfDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(1.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT((aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_threshold_test, l2_test_null_threshold)
{
    auto selfDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, (aclScalar*)nullptr), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_threshold_test, l2_test_empty_tensor)
{
    auto selfDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(1.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_threshold_test, l2_test_self_fp32)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_threshold_test, l2_test_self_fp16)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_threshold_test, ascend910B2_l2_test_self_bf16)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_threshold_test, l2_test_self_int32_not_supported)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_threshold_test, l2_test_self_double_not_supported)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_threshold_test, l2_test_self_bool_not_supported)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_threshold_test, l2_test_self_complex64_not_supported)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_threshold_test, l2_test_self_shape8)
{
    auto selfDesc = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_threshold_test, l2_test_self_shape9_not_supported)
{
    auto selfDesc = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_threshold_test, l2_test_out_dtype_must_match_self_dtype)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnThreshold, INPUT(selfDesc, threshold), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_threshold_test, l2_test_inplace_selfRef_fp32)
{
    auto selfRefDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnInplaceThreshold, INPUT(selfRefDesc, threshold), OUTPUT());

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_threshold_test, l2_test_inplace_selfRef_fp16)
{
    auto selfRefDesc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnInplaceThreshold, INPUT(selfRefDesc, threshold), OUTPUT());

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_threshold_test, l2_test_inplace_selfRef_int32_not_supported)
{
    auto selfRefDesc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto threshold = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnInplaceThreshold, INPUT(selfRefDesc, threshold), OUTPUT());

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

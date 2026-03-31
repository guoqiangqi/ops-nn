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
#include "../../../op_host/op_api/aclnn_logsoftmax_backward.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

class LogSoftmaxGradApiTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "LogSoftmaxGradApiTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "LogSoftmaxGradApiTest TearDown" << std::endl;
    }
};

TEST_F(LogSoftmaxGradApiTest, test_success_fp32_2d)
{
    vector<int64_t> grad_output_shape = {4, 8};
    vector<int64_t> output_shape = {4, 8};
    vector<int64_t> out_shape = {4, 8};

    auto grad_output_desc = TensorDesc(grad_output_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto output_desc = TensorDesc(output_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dim = -1;

    auto ut = OP_API_UT(
        aclnnLogSoftmaxBackward, INPUT(grad_output_desc, output_desc, dim),
        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(LogSoftmaxGradApiTest, test_success_fp32_3d)
{
    vector<int64_t> grad_output_shape = {2, 4, 8};
    vector<int64_t> output_shape = {2, 4, 8};
    vector<int64_t> out_shape = {2, 4, 8};

    auto grad_output_desc = TensorDesc(grad_output_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto output_desc = TensorDesc(output_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dim = -1;

    auto ut = OP_API_UT(
        aclnnLogSoftmaxBackward, INPUT(grad_output_desc, output_desc, dim),
        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(LogSoftmaxGradApiTest, test_success_fp16_2d)
{
    vector<int64_t> grad_output_shape = {4, 8};
    vector<int64_t> output_shape = {4, 8};
    vector<int64_t> out_shape = {4, 8};

    auto grad_output_desc = TensorDesc(grad_output_shape, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto output_desc = TensorDesc(output_shape, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t dim = -1;

    auto ut = OP_API_UT(
        aclnnLogSoftmaxBackward, INPUT(grad_output_desc, output_desc, dim),
        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(LogSoftmaxGradApiTest, test_success_fp32_larger_shape)
{
    vector<int64_t> grad_output_shape = {64, 128};
    vector<int64_t> output_shape = {64, 128};
    vector<int64_t> out_shape = {64, 128};

    auto grad_output_desc = TensorDesc(grad_output_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto output_desc = TensorDesc(output_shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto out_desc = TensorDesc(out_shape, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dim = -1;

    auto ut = OP_API_UT(
        aclnnLogSoftmaxBackward, INPUT(grad_output_desc, output_desc, dim),
        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(LogSoftmaxGradApiTest, test_success_bf16_2d)
{
    vector<int64_t> grad_output_shape = {4, 8};
    vector<int64_t> output_shape = {4, 8};
    vector<int64_t> out_shape = {4, 8};

    auto grad_output_desc = TensorDesc(grad_output_shape, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto output_desc = TensorDesc(output_shape, ACL_BF16, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto out_desc = TensorDesc(out_shape, ACL_BF16, ACL_FORMAT_ND);
    int64_t dim = -1;

    auto ut = OP_API_UT(
        aclnnLogSoftmaxBackward, INPUT(grad_output_desc, output_desc, dim),
        OUTPUT(out_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

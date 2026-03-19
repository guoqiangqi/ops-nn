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
#include "../../../op_api/aclnn_convolution_backward.h"
#include "op_api/op_api_def.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;
namespace {
class deformable_conv2d_backward_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "deformable_conv2d_backward_test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "deformable_conv2d_backward_test TearDown" << std::endl;
    }
};

TEST_F(deformable_conv2d_backward_test, test_DeformableConv2dBackward_FP16)
{
    auto input_tensor_desc = TensorDesc({1, 64, 128, 128}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 64, 128, 128}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({1, 64, 128, 128}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({1, 18, 128, 128}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({1, 64, 128, 128}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({64, 64, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({1, 18, 128, 128}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    int64_t groups = 1;
    int64_t deformable_groups = 1;
    bool modulated = true;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(deformable_conv2d_backward_test, test_DeformableConv2dBackward_FP32)
{
    auto input_tensor_desc = TensorDesc({2, 32, 64, 64}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({2, 32, 64, 64}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({2, 32, 64, 64}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({32, 32, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({2, 18, 64, 64}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({2, 32, 64, 64}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({32, 32, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({2, 18, 64, 64}, ACL_FLOAT, ACL_FORMAT_NCHW);

    int64_t groups = 1;
    int64_t deformable_groups = 1;
    bool modulated = true;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(deformable_conv2d_backward_test, ascend910B2_test_DeformableConv2dBackward_BF16)
{
    auto input_tensor_desc = TensorDesc({1, 64, 64, 64}, ACL_BF16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 64, 64, 64}, ACL_BF16, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({1, 64, 64, 64}, ACL_BF16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 3, 3}, ACL_BF16, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({1, 18, 64, 64}, ACL_BF16, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({1, 64, 64, 64}, ACL_BF16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({64, 64, 3, 3}, ACL_BF16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({1, 18, 64, 64}, ACL_BF16, ACL_FORMAT_NCHW);

    int64_t groups = 1;
    int64_t deformable_groups = 1;
    bool modulated = true;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(deformable_conv2d_backward_test, test_DeformableConv2dBackward_groups)
{
    auto input_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({64, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({1, 18, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({64, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({1, 18, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    int64_t groups = 4;
    int64_t deformable_groups = 1;
    bool modulated = true;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(deformable_conv2d_backward_test, test_DeformableConv2dBackward_deformable_groups)
{
    auto input_tensor_desc = TensorDesc({1, 32, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({1, 54, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({1, 32, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({1, 54, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    int64_t groups = 1;
    int64_t deformable_groups = 3;
    bool modulated = true;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(deformable_conv2d_backward_test, test_DeformableConv2dBackward_stride2)
{
    auto input_tensor_desc = TensorDesc({1, 32, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({1, 18, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({1, 32, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({1, 18, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    int64_t groups = 1;
    int64_t deformable_groups = 1;
    bool modulated = true;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{2, 2});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(deformable_conv2d_backward_test, test_DeformableConv2dBackward_dilation2)
{
    auto input_tensor_desc = TensorDesc({1, 32, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 64, 60, 60}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({1, 64, 60, 60}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({1, 18, 60, 60}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({1, 32, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({1, 18, 60, 60}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    int64_t groups = 1;
    int64_t deformable_groups = 1;
    bool modulated = true;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{2, 2});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{2, 2});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(deformable_conv2d_backward_test, test_DeformableConv2dBackward_modulated_false)
{
    auto input_tensor_desc = TensorDesc({1, 32, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_out_tensor_desc = TensorDesc({1, 64, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset_tensor_desc = TensorDesc({1, 18, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto gradInput = TensorDesc({1, 32, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({64, 32, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradOffset = TensorDesc({1, 18, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    int64_t groups = 1;
    int64_t deformable_groups = 1;
    bool modulated = false;
    auto kernel_size_desc = IntArrayDesc(vector<int64_t>{3, 3});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});

    auto ut = OP_API_UT(
        aclnnDeformableConv2dBackward,
        INPUT(
            input_tensor_desc, grad_output_tensor_desc, offset_out_tensor_desc, weight_tensor_desc, offset_tensor_desc,
            groups, deformable_groups, modulated, kernel_size_desc, stride_desc, padding_desc, dilation_desc),
        OUTPUT(gradInput, gradWeight, gradBias, gradOffset));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
} // namespace

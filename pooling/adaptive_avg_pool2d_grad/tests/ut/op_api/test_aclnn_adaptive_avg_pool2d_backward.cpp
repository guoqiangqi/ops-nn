/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_adaptive_avg_pool2d_backward.cpp
 * \brief
 */
#include <array>
#include <vector>
#include "gtest/gtest.h"
#include "aclnnop/level2/aclnn_adaptive_avg_pool2d_backward.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_adaptive_avg_pool2d_backward_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "_adaptive_avg_pool2d_backward_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "_adaptive_avg_pool2d_backward_test TearDown" << endl; }
};

TEST_F(l2_adaptive_avg_pool2d_backward_test, adaptive_avg_pool2d_backward_outputsize_one_one_NCHW)
{
    aclDataType dtype = ACL_FLOAT;

    auto grad_output_tensor_desc = TensorDesc({2, 2, 1, 1}, dtype, ACL_FORMAT_NCHW).ValueRange(-50, 50);
    auto input_tensor_desc = TensorDesc({2, 2, 2, 2}, dtype, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    auto output_tensor = TensorDesc({2, 2, 2, 2}, dtype, ACL_FORMAT_NCHW);
    auto ut = OP_API_UT(
        aclnnAdaptiveAvgPool2dBackward, INPUT(grad_output_tensor_desc, input_tensor_desc), OUTPUT(output_tensor));
    ut.TestPrecision();
}

TEST_F(l2_adaptive_avg_pool2d_backward_test, adaptive_avg_pool2d_backward_outputsize_one_one_CHW)
{
    aclDataType dtype = ACL_FLOAT;
    auto grad_output_tensor_desc = TensorDesc({2, 1, 1}, dtype, ACL_FORMAT_NCL).ValueRange(-50, 50);
    auto input_tensor_desc = TensorDesc({2, 2, 2}, dtype, ACL_FORMAT_NCL).ValueRange(-1, 1);
    auto output_tensor = TensorDesc({2, 2, 2}, dtype, ACL_FORMAT_NCL);
    auto ut = OP_API_UT(
        aclnnAdaptiveAvgPool2dBackward, INPUT(grad_output_tensor_desc, input_tensor_desc), OUTPUT(output_tensor));
    ut.TestPrecision();
}

TEST_F(l2_adaptive_avg_pool2d_backward_test, adaptive_avg_pool2d_backward_outputsize_one_one_NCHW_fp16)
{
    aclDataType dtype = ACL_FLOAT16;

    auto grad_output_tensor_desc = TensorDesc({2, 2, 1, 1}, dtype, ACL_FORMAT_NCHW).ValueRange(-50, 50);
    auto input_tensor_desc = TensorDesc({2, 2, 2, 2}, dtype, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    auto output_tensor = TensorDesc({2, 2, 2, 2}, dtype, ACL_FORMAT_NCHW).Precision(0.03, 0.03);
    auto ut = OP_API_UT(
        aclnnAdaptiveAvgPool2dBackward, INPUT(grad_output_tensor_desc, input_tensor_desc), OUTPUT(output_tensor));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_adaptive_avg_pool2d_backward_test, adaptive_avg_pool2d_backward_outputsize_one_one_shape_not_support)
{
    aclDataType dtype = ACL_FLOAT;
    auto grad_output_tensor_desc = TensorDesc({2, 2, 2, 1, 1}, dtype, ACL_FORMAT_ND).ValueRange(-50, 50);
    auto input_tensor_desc = TensorDesc({2, 2, 2, 2, 2}, dtype, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto output_tensor = TensorDesc({2, 2, 2, 2, 2}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnAdaptiveAvgPool2dBackward, INPUT(grad_output_tensor_desc, input_tensor_desc), OUTPUT(output_tensor));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_adaptive_avg_pool2d_backward_test, adaptive_avg_pool2d_backward_outputsize_one_one_dtype_not_support)
{
    aclDataType dtype = ACL_DOUBLE;
    auto grad_output_tensor_desc = TensorDesc({2, 1, 1}, dtype, ACL_FORMAT_ND).ValueRange(-50, 50);
    auto input_tensor_desc = TensorDesc({2, 2, 2, 2, 2}, dtype, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto output_tensor = TensorDesc({2, 2, 2, 2, 2}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnAdaptiveAvgPool2dBackward, INPUT(grad_output_tensor_desc, input_tensor_desc), OUTPUT(output_tensor));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_adaptive_avg_pool2d_backward_test, adaptive_avg_pool2d_backward_small_kernel_nchw_fp32)
{
    aclDataType dtype = ACL_FLOAT;
    auto grad_output_tensor_desc = TensorDesc({1, 128, 8, 8}, dtype, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto input_tensor_desc = TensorDesc({1, 128, 16, 16}, dtype, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    auto output_tensor = TensorDesc({1, 128, 16, 16}, dtype, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(
        aclnnAdaptiveAvgPool2dBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc),
        OUTPUT(output_tensor));

    ut.TestPrecision();
}

TEST_F(l2_adaptive_avg_pool2d_backward_test, adaptive_avg_pool2d_backward_small_kernel_nchw_fp16)
{
    aclDataType dtype = ACL_FLOAT16;
    auto grad_output_tensor_desc = TensorDesc({1, 128, 16, 16}, dtype, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto input_tensor_desc = TensorDesc({1, 128, 32, 32}, dtype, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    auto output_tensor = TensorDesc({1, 128, 32, 32}, dtype, ACL_FORMAT_NCHW).Precision(0.03, 0.03);

    auto ut = OP_API_UT(
        aclnnAdaptiveAvgPool2dBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc),
        OUTPUT(output_tensor));

    ut.TestPrecision();
}

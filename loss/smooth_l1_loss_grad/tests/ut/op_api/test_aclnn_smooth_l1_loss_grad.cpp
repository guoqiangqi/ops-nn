/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_smooth_l1_loss_grad.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

class smooth_l1_loss_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "smooth_l1_loss_grad_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "smooth_l1_loss_grad_test TearDown" << std::endl; }
};

TEST_F(smooth_l1_loss_grad_test, fp32_sigma_1)
{
    auto predictDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto labelDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto gradOutputDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    double sigma = 1.0;
    auto outDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSmoothL1LossGrad, INPUT(predictDesc, labelDesc, gradOutputDesc, sigma), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}

TEST_F(smooth_l1_loss_grad_test, fp16_sigma_1)
{
    auto predictDesc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto labelDesc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto gradOutputDesc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    double sigma = 1.0;
    auto outDesc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSmoothL1LossGrad, INPUT(predictDesc, labelDesc, gradOutputDesc, sigma), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}

TEST_F(smooth_l1_loss_grad_test, fp32_sigma_2)
{
    auto predictDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto labelDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto gradOutputDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    double sigma = 2.0;
    auto outDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSmoothL1LossGrad, INPUT(predictDesc, labelDesc, gradOutputDesc, sigma), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}

TEST_F(smooth_l1_loss_grad_test, fp32_sigma_0_5)
{
    auto predictDesc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto labelDesc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 0);
    auto gradOutputDesc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    double sigma = 0.5;
    auto outDesc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSmoothL1LossGrad, INPUT(predictDesc, labelDesc, gradOutputDesc, sigma), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}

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
#include <array>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_fused_adamw.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class FusedAdamWTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedAdamWTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FusedAdamWTest TearDown" << std::endl; }
};

TEST_F(FusedAdamWTest, case_nullptr)
{
    auto var = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxV = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto step = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto foundInf = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weightDecay = 0.01f;
    float eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;

    auto ut = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(nullptr, m, v, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut1 = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, nullptr, v, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    aclRet = ut1.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, nullptr, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    aclRet = ut2.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, nullptr, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    aclRet = ut3.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut4 = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, maxV, nullptr, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    aclRet = ut4.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut5 = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, maxV, grad, nullptr, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    aclRet = ut5.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(FusedAdamWTest, case_fp32_basic)
{
    auto var = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxV = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto step = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto foundInf = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weightDecay = 0.01f;
    float eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;

    auto ut = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(FusedAdamWTest, case_fp16_basic)
{
    auto var = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto m = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto v = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto maxV = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto step = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto foundInf = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weightDecay = 0.01f;
    float eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;

    auto ut = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(FusedAdamWTest, case_bf16_basic)
{
    auto var = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto m = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto v = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto maxV = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto step = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto foundInf = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weightDecay = 0.01f;
    float eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;

    auto ut = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(FusedAdamWTest, case_amsgrad)
{
    auto var = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxV = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto step = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto foundInf = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weightDecay = 0.01f;
    float eps = 1e-8f;
    bool amsgrad = true;
    bool maximize = false;

    auto ut = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(FusedAdamWTest, case_maximize)
{
    auto var = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxV = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto step = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto foundInf = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weightDecay = 0.01f;
    float eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = true;

    auto ut = OP_API_UT(
        aclnnFusedAdamW,
        INPUT(var, m, v, maxV, grad, step, gradScale, foundInf, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize),
        OUTPUT());
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}
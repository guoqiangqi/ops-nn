/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_nll_loss.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include <unistd.h>

using namespace std;

class l2_nll_loss_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "nll_loss_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "nll_loss_test TearDown" << endl; }
};

// ---- valid dtype / reduction matrix (GetWorkspaceSize only) ----
TEST_F(l2_nll_loss_test, float_int64_none)
{
    auto selfDesc = TensorDesc({3, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 4);
    auto weightDesc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_nll_loss_test, float_int64_mean)
{
    auto selfDesc = TensorDesc({8, 6}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({8}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 5);
    auto weightDesc = TensorDesc({6}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)1, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_nll_loss_test, float_int32_sum)
{
    auto selfDesc = TensorDesc({7, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({7}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 6);
    auto weightDesc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)2, (int64_t)5),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_nll_loss_test, bf16_uint8_mean)
{
    auto selfDesc = TensorDesc({10, 7}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({10}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 6);
    auto weightDesc = TensorDesc({7}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto totalWeightDesc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)1, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_nll_loss_test, fp16_int64_none)
{
    auto selfDesc = TensorDesc({5, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto weightDesc = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({5}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto totalWeightDesc = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// ---- error-code matrix ----
TEST_F(l2_nll_loss_test, err_reduction_out_of_range)
{
    auto selfDesc = TensorDesc({1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 0);
    auto weightDesc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)3, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_nll_loss_test, err_self_dtype_invalid)
{
    auto selfDesc = TensorDesc({1, 7}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 0);
    auto weightDesc = TensorDesc({7}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_nll_loss_test, err_weight_dtype_mismatch)
{
    auto selfDesc = TensorDesc({1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 0);
    auto weightDesc = TensorDesc({7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_nll_loss_test, err_self_nullptr)
{
    auto targetDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 0);
    auto weightDesc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT((aclTensor*)nullptr, targetDesc, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_nll_loss_test, err_target_nullptr)
{
    auto selfDesc = TensorDesc({1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto weightDesc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, (aclTensor*)nullptr, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_nll_loss_test, err_weight_nullptr)
{
    auto selfDesc = TensorDesc({1, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 0);
    auto outDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, (aclTensor*)nullptr, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_nll_loss_test, err_shape_target_mismatch)
{
    auto selfDesc = TensorDesc({4, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 6);
    auto weightDesc = TensorDesc({7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_nll_loss_test, err_weight_shape_invalid)
{
    auto selfDesc = TensorDesc({4, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto targetDesc = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 6);
    auto weightDesc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto totalWeightDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnNLLLoss, INPUT(selfDesc, targetDesc, weightDesc, (int64_t)0, (int64_t)-100),
                        OUTPUT(outDesc, totalWeightDesc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

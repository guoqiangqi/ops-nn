/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "../../../../op_host/op_api/aclnn_log_sigmoid_backward.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api/aclnn_util.h"
#include "opdev/platform.h"

using namespace op;

namespace {

bool CheckCurrentArchSupportsBf16()
{
    const auto curSoc = GetCurrentPlatformInfo().GetSocVersion();
    if (curSoc == SocVersion::ASCEND910B || curSoc == SocVersion::ASCEND910_93) {
        return true;
    }
    return Ops::NN::AclnnUtil::IsRegbase(GetCurrentPlatformInfo().GetCurNpuArch());
}

}  // namespace

class l2_log_sigmoid_backward_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "log_sigmoid_backward SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "log_sigmoid_backward TearDown" << std::endl; }
};

TEST_F(l2_log_sigmoid_backward_test, case_001_float)
{
    auto gradOutputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_log_sigmoid_backward_test, case_002_float16)
{
    auto gradOutputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.002, 0.002);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_log_sigmoid_backward_test, case_003_bfloat16)
{
    auto gradOutputDesc = TensorDesc({4, 5}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({4, 5}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({4, 5}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({4, 5}, ACL_BF16, ACL_FORMAT_ND).Precision(0.02, 0.02);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    if (CheckCurrentArchSupportsBf16()) {
        EXPECT_EQ(aclRet, ACLNN_SUCCESS);
        ut.TestPrecision();
    } else {
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_log_sigmoid_backward_test, case_004_scalar)
{
    auto gradOutputDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_log_sigmoid_backward_test, case_005_empty_tensor)
{
    auto gradOutputDesc = TensorDesc({1, 0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({1, 0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto bufferDesc = TensorDesc({1, 0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc({1, 0, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_log_sigmoid_backward_test, case_006_non_contiguous)
{
    auto gradOutputDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_HWCN).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_log_sigmoid_backward_test, case_007_nullptr)
{
    auto tensorDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;
    auto ut1 = OP_API_UT(aclnnLogSigmoidBackward, INPUT(nullptr, tensorDesc, tensorDesc), OUTPUT(tensorDesc));
    aclnnStatus aclRet = ut1.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
    auto ut2 = OP_API_UT(aclnnLogSigmoidBackward, INPUT(tensorDesc, nullptr, tensorDesc), OUTPUT(tensorDesc));
    aclRet = ut2.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
    auto ut3 = OP_API_UT(aclnnLogSigmoidBackward, INPUT(tensorDesc, tensorDesc, nullptr), OUTPUT(tensorDesc));
    aclRet = ut3.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
    auto ut4 = OP_API_UT(aclnnLogSigmoidBackward, INPUT(tensorDesc, tensorDesc, tensorDesc), OUTPUT(nullptr));
    aclRet = ut4.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_log_sigmoid_backward_test, case_008_shape_mismatch)
{
    auto gradOutputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_log_sigmoid_backward_test, case_009_output_shape_mismatch)
{
    auto gradOutputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_log_sigmoid_backward_test, case_010_output_dtype_mismatch)
{
    auto gradOutputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_log_sigmoid_backward_test, case_011_invalid_dtype)
{
    auto gradOutputDesc = TensorDesc({2, 3, 4}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-6, 6);
    auto bufferDesc = TensorDesc({2, 3, 4}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradInputDesc = TensorDesc({2, 3, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(gradOutputDesc, selfDesc, bufferDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_log_sigmoid_backward_test, case_012_max_dim)
{
    auto tensorDesc = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnLogSigmoidBackward, INPUT(tensorDesc, tensorDesc, tensorDesc), OUTPUT(tensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

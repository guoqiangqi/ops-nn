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
#include "opdev/op_log.h"
#include "../../../op_api/aclnn_softplus_grad.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

class l2_softplus_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftplusGrad Test Setup" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "SoftplusGrad Test TearDown" << std::endl;
    }
};

// normal float32
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_001_normal_float32)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// normal float16
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_002_normal_float16)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// normal bf16
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_003_normal_bf16)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // ut.TestPrecision();
}

// CheckNotNull - null gradients
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_004_exception_null_grad)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(selfDesc);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT((aclTensor*)nullptr, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull - null features
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_005_exception_null_self)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(gradDesc);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, (aclTensor*)nullptr), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull - null out
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_006_exception_null_out)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT((aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid - double not supported
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_007_exception_double_dtype_not_supported)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(gradDesc);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid - int32 not supported
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_008_exception_int32_dtype_not_supported)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(gradDesc);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtype - different dtype float + float16 (type promotion)
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_009_normal_different_dtype_float_float16)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// CheckDtype - different dtype float16 + bf16 (type promotion)
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_010_normal_different_dtype_float16_bf16)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// CheckShape - non-broadcastable shapes
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_011_exception_non_broadcastable_shape)
{
    auto gradDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Broadcast - row broadcast: grad {1, 4} vs feat {2, 4} -> out {2, 4}
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_012_normal_row_broadcast)
{
    auto gradDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// Broadcast - col broadcast: grad {2, 1} vs feat {2, 4} -> out {2, 4}
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_013_normal_col_broadcast)
{
    auto gradDesc = TensorDesc({2, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// Broadcast - scalar broadcast: grad {} vs feat {2, 4} -> out {2, 4}
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_014_normal_scalar_broadcast)
{
    auto gradDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// Broadcast - output shape mismatch after broadcast
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_015_exception_broadcast_output_mismatch)
{
    auto gradDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    // out should be {2, 4} but we set {1, 4}
    auto outDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Empty tensor - features is empty
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_016_normal_empty_tensor)
{
    auto gradDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(gradDesc);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// Large shape
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_017_normal_large_shape)
{
    auto gradDesc = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// Not contiguous
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_018_normal_not_contiguous)
{
    auto gradDesc = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {5, 2}).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {5, 2}).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// Scalar input
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_019_normal_scalar)
{
    auto gradDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Large dims - 9 dims exceeds MAX_DIM(8)
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_020_exception_large_dims)
{
    auto gradDesc = TensorDesc({1, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({1, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 5d shape
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_021_normal_5d_shape)
{
    auto gradDesc = TensorDesc({2, 4, 8, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2, 4, 8, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// Specific values
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_022_normal_specific_values)
{
    auto gradDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 0.5, -0.5, 0.0, 1.0, 2.0, -1.0, 0.0});
    auto selfDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.0, 3.0});
    auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

// CheckFormat - ND format with different formats
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_023_normal_format)
{
    vector<aclFormat> ValidList = {
        ACL_FORMAT_ND,
        ACL_FORMAT_NCHW,
        ACL_FORMAT_NHWC,
    };

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto gradDesc = TensorDesc({2, 4}, ACL_FLOAT, ValidList[i]).ValueRange(-1, 1);
        auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ValidList[i]).ValueRange(-2, 2);
        auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

        auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(aclRet, ACL_SUCCESS);
    }
}

// Undefined dtype
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_024_exception_undefined_dtype)
{
    auto gradDesc = TensorDesc({2, 4}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 4}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(gradDesc);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 1d large shape
TEST_F(l2_softplus_grad_test, softplus_grad_testcase_025_normal_1d_large)
{
    auto gradDesc = TensorDesc({2048}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto selfDesc = TensorDesc({2048}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc(gradDesc).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSoftplusGrad, INPUT(gradDesc, selfDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // ut.TestPrecision();
}

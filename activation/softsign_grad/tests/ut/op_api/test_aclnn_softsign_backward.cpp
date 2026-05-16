/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../op_api/aclnn_softsign_backward.h"
#include <vector>
#include <array>
#include "gtest/gtest.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_softsign_backward_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "softsign_backward_test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "softsign_backward_test TearDown" << std::endl;
    }
};

// Normal: FLOAT_ND
TEST_F(l2_softsign_backward_test, l2_softsign_backward_normal_FLOAT_ND)
{
    auto gradientsDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// Normal: FLOAT16_ND
TEST_F(l2_softsign_backward_test, l2_softsign_backward_normal_FLOAT16_ND)
{
    auto gradientsDesc = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// Normal: BF16_ND
TEST_F(l2_softsign_backward_test, l2_softsign_backward_normal_BF16_ND)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// Normal: FLOAT_NCHW
TEST_F(l2_softsign_backward_test, l2_softsign_backward_normal_FLOAT_NCHW)
{
    auto gradientsDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto featuresDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto outDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// Normal: FLOAT_5D
TEST_F(l2_softsign_backward_test, l2_softsign_backward_normal_FLOAT_5D)
{
    auto gradientsDesc = TensorDesc({2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NDHWC);
    auto featuresDesc = TensorDesc({2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NDHWC);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NDHWC);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// Edge: empty tensor
TEST_F(l2_softsign_backward_test, l2_softsign_backward_normal_empty_tensor)
{
    auto gradientsDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// Edge: value range [-1, 1]
TEST_F(l2_softsign_backward_test, l2_softsign_backward_normal_valuerange)
{
    auto gradientsDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto featuresDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// Abnormal: gradients nullptr
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_gradients_nullptr)
{
    auto gradientsDesc = nullptr;
    auto featuresDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// Abnormal: features nullptr
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_features_nullptr)
{
    auto gradientsDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = nullptr;
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// Abnormal: out nullptr
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_out_nullptr)
{
    auto gradientsDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = nullptr;

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// Abnormal: unsupported dtype INT32
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_INT32)
{
    auto gradientsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: unsupported dtype INT64
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_INT64)
{
    auto gradientsDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: unsupported dtype INT8
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_INT8)
{
    auto gradientsDesc = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: unsupported dtype BOOL
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_BOOL)
{
    auto gradientsDesc = TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: unsupported dtype COMPLEX64
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_COMPLEX64)
{
    auto gradientsDesc = TensorDesc({2}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_COMPLEX64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: unsupported dtype UNDEFINED
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_UNDEFINED)
{
    auto gradientsDesc = TensorDesc({2}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: output dtype mismatch (INT32 out with FLOAT input)
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_out_INT32)
{
    auto gradientsDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: shape mismatch between gradients and features
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_shape_mismatch)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: 10D tensor (exceeds max rank)
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_shape_10D)
{
    auto gradientsDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Abnormal: dtype mismatch between gradients and features
TEST_F(l2_softsign_backward_test, l2_softsign_backward_abnormal_dtype_mismatch)
{
    auto gradientsDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto featuresDesc = TensorDesc({2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSoftsignBackward, INPUT(gradientsDesc, featuresDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

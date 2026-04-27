/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../op_api/aclnn_elu.h"
#include <vector>
#include <array>
#include <complex>
#include "gtest/gtest.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_elu_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "elu_test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "elu_test TearDown" << std::endl;
    }
};

// 正常场景_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// alpha = inf场景_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_inf_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0f / 0.0f;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    // ut.TestPrecision();
}

// alpha = inf场景_DOUBLE_ND
TEST_F(l2_elu_test, l2_elu_inf_DOUBLE_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_DOUBLE, ACL_FORMAT_ND);
    float alpha = 1.0f / 0.0f;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_DOUBLE, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    // ut.TestPrecision();
}

// 正常场景_FLOAT_NCHW_INPLACE
TEST_F(l2_elu_test, l2_elu_normal_FLOAT_NCHW_INPLACE)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);

    auto ut = OP_API_UT(aclnnInplaceElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_FLOAT16_NHWC
TEST_F(l2_elu_test, l2_elu_normal_FLOAT16_NHWC)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NHWC);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_ratio_uint8_NDHWC
TEST_F(l2_elu_test, l2_elu_normal_ratio_uint8_NDHWC)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NDHWC);
    uint8_t alpha = 1;
    auto alphaDesc = ScalarDesc(alpha);
    uint8_t scale = 1;
    auto scaleDesc = ScalarDesc(scale);
    uint8_t inputScale = 1;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NDHWC);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_alpha_1/2_NCHW_NHWC
TEST_F(l2_elu_test, l2_elu_normal_alpha_half_NCHW_NHWC)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    float alpha = 0.5;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_alpha_2_ND
TEST_F(l2_elu_test, l2_elu_normal_alpha_2_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 2.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_scale_1/2_ND
TEST_F(l2_elu_test, l2_elu_normal_scale_half_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 0.5;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_scale_2_ND
TEST_F(l2_elu_test, l2_elu_normal_scale_2_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 2.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_input_scale_1/2_ND
TEST_F(l2_elu_test, l2_elu_normal_input_scale_half_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 0.5;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_input_scale_2_ND
TEST_F(l2_elu_test, l2_elu_normal_input_scale_2_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 2.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 空tensor场景
TEST_F(l2_elu_test, l2_elu_normal_empty_tensor)
{
    auto selfDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// CheckNotNull_self_nullptr
TEST_F(l2_elu_test, l2_elu_abnormal_self_nullptr)
{
    auto selfDesc = nullptr;
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull_alpha_nullptr
TEST_F(l2_elu_test, l2_elu_abnormal_alpha_nullptr)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto alphaDesc = nullptr;
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull_scale_nullptr
TEST_F(l2_elu_test, l2_elu_abnormal_scale_nullptr)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    auto scaleDesc = nullptr;
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull_inputScale_nullptr
TEST_F(l2_elu_test, l2_elu_abnormal_inputScale_nullptr)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    auto inputScaleDesc = nullptr;
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull_out_nullptr
TEST_F(l2_elu_test, l2_elu_abnormal_out_nullptr)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = nullptr;

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid_self_INT32
TEST_F(l2_elu_test, l2_elu_abnormal_self_INT32)
{
    auto selfDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_INT64
TEST_F(l2_elu_test, l2_elu_abnormal_self_INT64)
{
    auto selfDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_INT16
TEST_F(l2_elu_test, l2_elu_abnormal_self_INT16)
{
    auto selfDesc = TensorDesc({2}, ACL_INT16, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_INT8
TEST_F(l2_elu_test, l2_elu_abnormal_self_INT8)
{
    auto selfDesc = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_UINT8
TEST_F(l2_elu_test, l2_elu_abnormal_self_UINT8)
{
    auto selfDesc = TensorDesc({2}, ACL_UINT8, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_BOOL
TEST_F(l2_elu_test, l2_elu_abnormal_self_BOOL)
{
    auto selfDesc = TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_COMPLEX64
TEST_F(l2_elu_test, l2_elu_abnormal_self_COMPLEX64)
{
    auto selfDesc = TensorDesc({2}, ACL_COMPLEX64, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_COMPLEX64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_COMPLEX128
TEST_F(l2_elu_test, l2_elu_abnormal_self_COMPLEX128)
{
    auto selfDesc = TensorDesc({2}, ACL_COMPLEX128, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_COMPLEX128, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid_self_UNDEFINED
TEST_F(l2_elu_test, l2_elu_abnormal_self_UNDEFINED)
{
    auto selfDesc = TensorDesc({2}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckPromoteType_out_INT32
TEST_F(l2_elu_test, l2_elu_abnormal_out_INT32)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckShape_unequal
TEST_F(l2_elu_test, l2_elu_abnormal_shape_unequal)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckShape_10D
TEST_F(l2_elu_test, l2_elu_abnormal_shape_10D)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 数据范围[-1，1]
TEST_F(l2_elu_test, l2_elu_normal_valuerange)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 非连续
TEST_F(l2_elu_test, l2_elu_normal_uncontiguous)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// david 正常场景_BF16_ND
TEST_F(l2_elu_test, ascend950_l2_elu_normal_BF16_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_BF16, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    // precision simulate
    ut.TestPrecision();
}

// 正常场景_大尺寸tensor_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_large_tensor_FLOAT_ND)
{
    auto selfDesc = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_5D_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_5D_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_6D_FLOAT16_ND
TEST_F(l2_elu_test, l2_elu_normal_6D_FLOAT16_ND)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_7D_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_7D_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_8D_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_8D_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_边界值测试_极大值
TEST_F(l2_elu_test, l2_elu_normal_boundary_max_value)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(10000, 100000);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_边界值测试_极小值
TEST_F(l2_elu_test, l2_elu_normal_boundary_min_value)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-100000, -10000);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_特殊参数组合_alpha_scale_inputScale组合
TEST_F(l2_elu_test, l2_elu_normal_special_params_combination)
{
    auto selfDesc = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 0.3;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 0.7;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.5;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_alpha_zero_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_alpha_zero_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 0.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_scale_zero_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_scale_zero_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 0.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_input_scale_zero_FLOAT_ND
TEST_F(l2_elu_test, l2_elu_normal_input_scale_zero_FLOAT_ND)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 0.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_DOUBLE数据类型_更多组合测试
TEST_F(l2_elu_test, l2_elu_normal_DOUBLE_more_tests)
{
    auto selfDesc = TensorDesc({3, 3, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    float alpha = 2.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.5;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 0.8;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({3, 3, 3}, ACL_DOUBLE, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_inplace操作_更多维度测试
TEST_F(l2_elu_test, l2_elu_normal_inplace_more_dims)
{
    auto selfDesc = TensorDesc({4, 4, 4, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);

    auto ut = OP_API_UT(aclnnInplaceElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// ascend910B平台测试_FLOAT16_ND
TEST_F(l2_elu_test, ascend910B_l2_elu_normal_FLOAT16_ND)
{
    auto selfDesc = TensorDesc({128, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({128, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// ascend910B平台测试_BF16_ND
TEST_F(l2_elu_test, ascend910B_l2_elu_normal_BF16_ND)
{
    auto selfDesc = TensorDesc({64, 64}, ACL_BF16, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({64, 64}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_类型转换测试_BF16到FLOAT
TEST_F(l2_elu_test, l2_elu_normal_type_conversion_bf16_to_float)
{
    auto selfDesc = TensorDesc({8, 8}, ACL_BF16, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_类型转换测试_FLOAT16到FLOAT
TEST_F(l2_elu_test, l2_elu_normal_type_conversion_fp16_to_float)
{
    auto selfDesc = TensorDesc({8, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_negative_alpha测试
TEST_F(l2_elu_test, l2_elu_normal_negative_alpha)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = -1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_negative_scale测试
TEST_F(l2_elu_test, l2_elu_normal_negative_scale)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = -1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_negative_input_scale测试
TEST_F(l2_elu_test, l2_elu_normal_negative_input_scale)
{
    auto selfDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = -1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}

// 正常场景_超大tensor_维度接近上限
TEST_F(l2_elu_test, l2_elu_normal_large_tensor_near_limit)
{
    auto selfDesc = TensorDesc({256, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    float alpha = 1.0;
    auto alphaDesc = ScalarDesc(alpha);
    float scale = 1.0;
    auto scaleDesc = ScalarDesc(scale);
    float inputScale = 1.0;
    auto inputScaleDesc = ScalarDesc(inputScale);
    auto outDesc = TensorDesc({256, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnElu, INPUT(selfDesc, alphaDesc, scaleDesc, inputScaleDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    ut.TestPrecision();
}
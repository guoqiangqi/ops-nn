/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <limits>
#include <vector>
#include <gtest/gtest.h>

#include "../../../op_api/aclnn_shrink.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_shrink_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "shrink_test Setup" << std::endl; }
    static void TearDownTestCase() { std::cout << "shrink_test TearDown" << std::endl; }
};

// 正向：fp16/fp32，输入输出 dtype 一致
TEST_F(l2_shrink_test, case_normal_fp16)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_shrink_test, case_normal_fp32)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

// 空 Tensor 直接成功返回
TEST_F(l2_shrink_test, case_empty_tensor)
{
    auto tensor_desc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// rank=0 标量 Tensor
TEST_F(l2_shrink_test, case_scalar_rank0)
{
    auto tensor_desc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// lambd=0 边界：所有非零元素进入正/负区域
TEST_F(l2_shrink_test, case_lambd_zero_boundary)
{
    auto tensor_desc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(0.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

// 非连续输入
TEST_F(l2_shrink_test, case_not_contiguous)
{
    auto tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 输入输出 dtype 必须一致（spec: output_y.dtype = input_x.dtype）
TEST_F(l2_shrink_test, case_dtype_mismatch_fp16_to_fp32)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_shrink_test, case_dtype_mismatch_fp32_to_fp16)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_shrink_test, case_dtype_double)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空指针
TEST_F(l2_shrink_test, case_nullptr)
{
    auto tensor_desc = TensorDesc({5, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(nullptr, lambd, bias), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnShrink, INPUT(tensor_desc, nullptr, bias), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize2 = 0;
    aclnnStatus aclRet2 = ut2.TestGetWorkspaceSize(&workspaceSize2);
    EXPECT_EQ(aclRet2, ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, nullptr), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize3 = 0;
    aclnnStatus aclRet3 = ut3.TestGetWorkspaceSize(&workspaceSize3);
    EXPECT_EQ(aclRet3, ACLNN_ERR_PARAM_NULLPTR);

    auto ut4 = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(nullptr));
    uint64_t workspaceSize4 = 0;
    aclnnStatus aclRet4 = ut4.TestGetWorkspaceSize(&workspaceSize4);
    EXPECT_EQ(aclRet4, ACLNN_ERR_PARAM_NULLPTR);
}

// shape 不一致
TEST_F(l2_shrink_test, case_shape_mismatch)
{
    auto tensor_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({6}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// rank > 8 拒绝
TEST_F(l2_shrink_test, case_rank_nine)
{
    auto tensor_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// lambd 负值/NaN/+Inf 全部拒绝（NaN 与 0 比较为 false，必须显式 finite 校验）
TEST_F(l2_shrink_test, case_lambd_invalid)
{
    auto tensor_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto utNeg = OP_API_UT(aclnnShrink, INPUT(tensor_desc, ScalarDesc(-1.0f), bias), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(utNeg.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto utNan =
        OP_API_UT(aclnnShrink, INPUT(tensor_desc, ScalarDesc(numeric_limits<float>::quiet_NaN()), bias),
                  OUTPUT(out_tensor_desc));
    EXPECT_EQ(utNan.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto utInf =
        OP_API_UT(aclnnShrink, INPUT(tensor_desc, ScalarDesc(numeric_limits<float>::infinity()), bias),
                  OUTPUT(out_tensor_desc));
    EXPECT_EQ(utInf.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto utNegInf =
        OP_API_UT(aclnnShrink, INPUT(tensor_desc, ScalarDesc(-numeric_limits<float>::infinity()), bias),
                  OUTPUT(out_tensor_desc));
    EXPECT_EQ(utNegInf.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// bias 要求有限值
TEST_F(l2_shrink_test, case_bias_invalid)
{
    auto tensor_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto out_tensor_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto utNan =
        OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, ScalarDesc(numeric_limits<float>::quiet_NaN())),
                  OUTPUT(out_tensor_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(utNan.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto utInf =
        OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, ScalarDesc(numeric_limits<float>::infinity())),
                  OUTPUT(out_tensor_desc));
    EXPECT_EQ(utInf.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

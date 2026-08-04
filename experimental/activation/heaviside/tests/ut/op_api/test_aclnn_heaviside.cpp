/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_heaviside.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;

class l2_heaviside_test : public testing::Test {};

static void RunSuccessCase(const std::vector<int64_t>& shape, aclDataType dtype, double precision)
{
    auto xDesc = TensorDesc(shape, dtype, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto valuesDesc = TensorDesc(shape, dtype, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outDesc = TensorDesc(shape, dtype, ACL_FORMAT_ND).Precision(precision, precision);
    auto ut = OP_API_UT(aclnnHeaviside, INPUT(xDesc, valuesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_heaviside_test, float) { RunSuccessCase({2, 4}, ACL_FLOAT, 0.0001); }
TEST_F(l2_heaviside_test, float16) { RunSuccessCase({2, 4}, ACL_FLOAT16, 0.001); }
TEST_F(l2_heaviside_test, bfloat16) { RunSuccessCase({2, 4}, ACL_BF16, 0.01); }
TEST_F(l2_heaviside_test, int8) { RunSuccessCase({1024}, ACL_INT8, 0.0); }
TEST_F(l2_heaviside_test, int32) { RunSuccessCase({513}, ACL_INT32, 0.0); }
TEST_F(l2_heaviside_test, int64) { RunSuccessCase({257}, ACL_INT64, 0.0); }
TEST_F(l2_heaviside_test, scalar) { RunSuccessCase({}, ACL_FLOAT, 0.0001); }
TEST_F(l2_heaviside_test, empty) { RunSuccessCase({2, 0}, ACL_FLOAT, 0.0001); }
TEST_F(l2_heaviside_test, max_dim) { RunSuccessCase({1, 1, 1, 1, 1, 1, 1, 8}, ACL_FLOAT16, 0.001); }
TEST_F(l2_heaviside_test, multi_core_tail) { RunSuccessCase({65537}, ACL_FLOAT, 0.0001); }

TEST_F(l2_heaviside_test, fixed_sign_and_zero_values)
{
    auto xDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(std::vector<float>{-2.0f, 3.0f, 0.0f, -0.0f});
    auto valuesDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Value(std::vector<float>{7.0f, 8.0f, 9.0f, 10.0f});
    auto outDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnHeaviside, INPUT(xDesc, valuesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_heaviside_test, invalid_dtype)
{
    auto xDesc = TensorDesc({2, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto valuesDesc = TensorDesc({2, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnHeaviside, INPUT(xDesc, valuesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_heaviside_test, dtype_mismatch)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valuesDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnHeaviside, INPUT(xDesc, valuesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_heaviside_test, shape_mismatch)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto valuesDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnHeaviside, INPUT(xDesc, valuesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_heaviside_test, null_x)
{
    auto valuesDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnHeaviside, INPUT(nullptr, valuesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

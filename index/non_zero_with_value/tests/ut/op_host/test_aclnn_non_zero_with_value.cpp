/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#include <array>
#include <vector>

#include "../../../op_api/aclnn_non_zero_with_value.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include <unistd.h>

using namespace op;
using namespace std;

class l2_non_zero_with_value_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "non_zero_with_value_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "non_zero_with_value_test TearDown" << std::endl; }
};

// 合法:fp32 2D,transpose=true,dtype=int32
TEST_F(l2_non_zero_with_value_test, aclnnNonZeroWithValue_01_float32_2d)
{
    auto xDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto valueDesc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto indexDesc = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto countDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnNonZeroWithValue, INPUT(xDesc, true, static_cast<int64_t>(3)),
                        OUTPUT(valueDesc, indexDesc, countDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 空指针
TEST_F(l2_non_zero_with_value_test, aclnnNonZeroWithValue_02_nullptr)
{
    auto valueDesc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    auto countDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnNonZeroWithValue, INPUT(nullptr, true, static_cast<int64_t>(3)),
                        OUTPUT(valueDesc, indexDesc, countDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 错误 x dtype(fp16 不支持)
TEST_F(l2_non_zero_with_value_test, aclnnNonZeroWithValue_03_error_dtype)
{
    auto xDesc = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto valueDesc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    auto countDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnNonZeroWithValue, INPUT(xDesc, true, static_cast<int64_t>(3)),
                        OUTPUT(valueDesc, indexDesc, countDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 非 2D 输入
TEST_F(l2_non_zero_with_value_test, aclnnNonZeroWithValue_04_error_rank)
{
    auto xDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto valueDesc = TensorDesc({24}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({48}, ACL_INT32, ACL_FORMAT_ND);
    auto countDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnNonZeroWithValue, INPUT(xDesc, true, static_cast<int64_t>(3)),
                        OUTPUT(valueDesc, indexDesc, countDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// transpose=false 不支持
TEST_F(l2_non_zero_with_value_test, aclnnNonZeroWithValue_05_transpose_false)
{
    auto xDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto valueDesc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indexDesc = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    auto countDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnNonZeroWithValue, INPUT(xDesc, false, static_cast<int64_t>(3)),
                        OUTPUT(valueDesc, indexDesc, countDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

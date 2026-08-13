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
#include <vector>

#include "../../../op_api/aclnn_broadcast_gradient_args.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

class l2_broadcast_gradient_args_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "broadcast_gradient_args_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "broadcast_gradient_args_test TearDown" << std::endl; }
};

// 正常用例：int32，标准广播场景
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_01_int32_normal)
{
    auto x1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 1, 4, 1, 6});
    auto x2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 3, 1, 5, 1});
    auto y1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// int64数据类型
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_02_int64)
{
    auto x1Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{2, 1, 4, 1, 6});
    auto x2Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{2, 3, 1, 5, 1});
    auto y1Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// x1/x2长度不同
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_03_different_len)
{
    auto x1Desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{4, 1, 6});
    auto x2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 3, 1, 5, 1});
    auto y1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 空shape
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_04_empty_shape)
{
    auto x1Desc = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
    auto x2Desc = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
    auto y1Desc = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 完全相同的shape（输出为空）
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_05_all_equal)
{
    auto x1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 1, 4, 1, 6});
    auto x2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 1, 4, 1, 6});
    auto y1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// dtype不一致（应报错）
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_06_dtype_mismatch)
{
    auto x1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 1, 4, 1, 6});
    auto x2Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{2, 3, 1, 5, 1});
    auto y1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 不支持的dtype（应报错）
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_07_unsupport_dtype)
{
    auto x1Desc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto x2Desc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto y1Desc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y2Desc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 非法输入shape（非1D，应报错）
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_08_not_1d)
{
    auto x1Desc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 1, 4, 1, 6, 0});
    auto x2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 3, 1, 5, 1});
    auto y1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空指针（应报错）
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_09_nullptr)
{
    auto x1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 1, 4, 1, 6});
    auto x2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 3, 1, 5, 1});
    auto y1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    // x1为空
    auto ut_x1 = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(nullptr, x2Desc), OUTPUT(y1Desc, y2Desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut_x1.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    // y1为空
    auto ut_y1 = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(nullptr, y2Desc));
    aclRet = ut_y1.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 输出dtype与输入不一致（应报错）
TEST_F(l2_broadcast_gradient_args_test, Ascend950_aclnnBroadcastGradientArgs_10_output_dtype_mismatch)
{
    auto x1Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 1, 4, 1, 6});
    auto x2Desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{2, 3, 1, 5, 1});
    auto y1Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto y2Desc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnBroadcastGradientArgs, INPUT(x1Desc, x2Desc), OUTPUT(y1Desc, y2Desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

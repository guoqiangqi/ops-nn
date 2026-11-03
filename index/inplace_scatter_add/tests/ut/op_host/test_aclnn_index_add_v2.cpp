/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

#include "../../../op_host/op_api/aclnn_index_add_v2.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_index_add_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "aclnnIndexAddV2_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "aclnnIndexAddV2_test TearDown" << std::endl; }
};

TEST_F(l2_index_add_v2_test, case_NULLPTR_0)
{
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT((aclTensor*)nullptr, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT((aclTensor*)nullptr));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_v2_test, case_NULLPTR_1)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int64_t dims = 0;
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, (aclTensor*)nullptr, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_v2_test, case_NULLPTR_2)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, (aclTensor*)nullptr, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_DOUBLE)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_DOUBLE, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_DOUBLE, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(static_cast<double>(1.0f));
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT_self_dim3)
{
    auto tensor_desc = TensorDesc({5, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(static_cast<float>(1.0f));
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_type_self)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_COMPLEX64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_type_index)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_type_source)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_COMPLEX64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_type_source_self)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_shape_dim)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 10;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_shape_self_source)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_shape_index)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(0, 10);
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_error_shape_index_source)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({5}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT_mode_0)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 0;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    ut.TestPrecision();
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT_mode_0_scalar_2)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(2.0f);
    int64_t mode = 0;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT_mode_0_int32)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1);
    int64_t mode = 0;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT_mode_0_int32_dim_1)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 1;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 0;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT_empty_source)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({0}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{});
    auto source_desc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 0;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_index_add_v2_test, Ascend910B_case_FLOAT_empty_self)
{
    auto tensor_desc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int32_t dims = 0;
    auto index_desc = TensorDesc({0}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{});
    auto source_desc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 0;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// T13 看护（fix-5①②，DEC-007=A）: 浮点 alpha × 整型 self 受理（原 CanCast 语义拒绝 161002），
// 第一段校验通过后 mode=1 正常分派（截断语义由 aclnn 层 L0_004/062/112 与 supplement 用例看护数值面）。
TEST_F(l2_index_add_v2_test, case_alpha_float_self_int32_accept)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(2.5f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// T13 看护（fix-5① BOOL 方向维持 + fix-10⑦ 口径）: 非 BOOL alpha × BOOL self 仍拒绝 161002。
TEST_F(l2_index_add_v2_test, case_alpha_float_self_bool_reject)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_BOOL, ACL_FORMAT_NCHW);
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_BOOL, ACL_FORMAT_NCHW);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// T13 看护（fix-6②）: 0 维 self 第一段直接拒绝 161002（V2 路由，"DimNum of self should be in range [1, 8]"）。
TEST_F(l2_index_add_v2_test, case_self_zero_dim)
{
    auto tensor_desc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_NCHW);
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// T13 看护（fix-6⑤ 相关行）: self 与 out dtype 不一致拒绝 161002（日志文案 "out dtype"）。
TEST_F(l2_index_add_v2_test, case_out_dtype_mismatch)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 1;
    auto out_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(out_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// T13 看护（fix-5④）: mode=0 违例（dim ∉ {0,-2}）直接 161002（"Do not support mode == 0"），
// 不再经 nullptr 中转落 561103。source 形状与 self 匹配（dimStd 以外逐维相等）以越过 CheckShape。
TEST_F(l2_index_add_v2_test, case_mode0_dim_violation)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int64_t dims = 1;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 0;

    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// T13 看护（fix-5③ 目标行为）: ASCEND350 平台 mode=0 非白名单 dtype（INT64 ∉ {FLOAT,FLOAT16,INT32,INT16,BF16}）
// 被 IsAICoreSupport 白名单门控拒绝 161002，而非静默 Cast 精度损失。
// 注：UT stub 的 SocVersion 枚举序（ASCEND350=4 ∈ [ASCEND910B=1, ASCEND910E=5]）与真实 CANN 枚举
// （ASCEND350=12 > ASCEND910E=4）不同——stub 下门控经区间子句生效，真实硬件经 ==ASCEND350 子句生效，
// 观测行为一致（350 上白名单生效）；:61 行级求值由 case_mode0_soc_out_of_interval_gate_skipped 补充。
TEST_F(l2_index_add_v2_test, case_mode0_ascend350_nonwhitelist_dtype_reject)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_INT64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 0;

    SocVersionManager socVersionManager(SocVersion::ASCEND350);
    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// T13 看护（fix-5③ :61 行级求值）: SocVersion 在 [ASCEND910B, ASCEND910E] 区间外（ASCEND910）时
// 短路求值 `|| SocVersion == ASCEND350` 操作数（:61 行被执行），门控整段跳过——mode=0 非白名单 dtype
// 在未注册平台上放行（区间外平台不属 fix-5③ 已注册平台门控范围）。
TEST_F(l2_index_add_v2_test, case_mode0_soc_out_of_interval_gate_skipped)
{
    auto tensor_desc = TensorDesc({5, 3}, ACL_INT64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    int64_t dims = 0;
    auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
    auto source_desc = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(1.0f);
    int64_t mode = 0;

    SocVersionManager socVersionManager(SocVersion::ASCEND910);
    auto ut = OP_API_UT(aclnnIndexAddV2, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc, mode),
                        OUTPUT(tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

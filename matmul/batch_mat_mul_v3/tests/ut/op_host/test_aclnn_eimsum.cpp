/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_einsum.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/inner/types.h"
#include "opdev/platform.h"

using namespace op;

class l2_einsum_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_einsum_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_einsum_test TearDown" << std::endl; }
};

// 检查入参是否为nullptr
TEST_F(l2_einsum_test, case_nullptr_1)
{
    auto input1 = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "bhid,bhijd->bhij";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(nullptr, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_einsum_test, case_nullptr_2)
{
    auto input1 = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "bhid,bhijd->bhij";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 不支持类型
TEST_F(l2_einsum_test, case_invalid_dType_1)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_invalid_dType_2)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_invalid_dType_3)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_INT16, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_invalid_format)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_INT16, ACL_FORMAT_ND);
    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// tensor 数量不对
TEST_F(l2_einsum_test, case_invalid_tensor_num)
{
    auto input1 = TensorDesc({2, 2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// tensor dtype不一致
TEST_F(l2_einsum_test, case_invalid_tensor_dtype)
{
    auto input1 = TensorDesc({2, 2, 3, 4}, ACL_INT16, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_INT32, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// Dim不对
TEST_F(l2_einsum_test, case_invalid_dim_1)
{
    auto input1 = TensorDesc({2, 2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_invalid_dim_2)
{
    auto input1 = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_invalid_dim_3)
{
    auto input1 = TensorDesc({1, 2, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_invalid_dim_4)
{
    auto input1 = TensorDesc({1, 2, 3, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_invalid_dim_5)
{
    auto input1 = TensorDesc({2, 2, 3, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_INT32, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空tesor传入
TEST_F(l2_einsum_test, case_empty_tensor_1)
{
    auto input1 = TensorDesc({1, 0, 3, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 0, 3, 5, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 0, 3, 5}, ACL_INT32, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_empty_tensor_2)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 0, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 0}, ACL_INT32, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_norm_2)
{
    auto input1 = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto input2 = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "a,b->ab";
    auto out = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_einsum_test, case_abcd_abced_success_fp16)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_einsum_test, case_abcd_abced_success_int32)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_INT32, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_einsum_test, case_abcd_abced_out_dim0_mismatch)
{
    auto input1 = TensorDesc({2, 2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto input2 = TensorDesc({2, 2, 3, 5, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_abcd_abced_out_dim1_mismatch)
{
    auto input1 = TensorDesc({2, 2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto input2 = TensorDesc({2, 2, 3, 5, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({2, 1, 3, 5}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_einsum_test, case_equation_nullptr)
{
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, (char*)nullptr), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_einsum_test, case_unmatched_equation)
{
    auto input1 = TensorDesc({2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto input2 = TensorDesc({3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "ij,jk->ik";
    auto out = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 覆盖 aclnnEinsum 的执行体 - 使用支持的 equation "abcd,abced->abce"
TEST_F(l2_einsum_test, aclnnEinsumExecute)
{
    auto t1 = TensorDesc({1, 2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    auto t2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    const aclTensor* tensors[] = {t1, t2};
    aclTensorList* tensorList = aclCreateTensorList(tensors, 2);
    ASSERT_NE(tensorList, nullptr);
    const char* equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnEinsumGetWorkspaceSize(tensorList, equation, out, &workspaceSize, &executor);
    EXPECT_TRUE(ret == ACLNN_SUCCESS || ret == ACLNN_ERR_INNER_NULLPTR);
    if (executor != nullptr) {
        auto execRet = aclnnEinsum(nullptr, 0, executor, nullptr);
        EXPECT_TRUE(execRet == ACLNN_SUCCESS || execRet == ACLNN_ERR_INNER_NULLPTR);
        delete executor;
    }
    aclDestroyTensorList(tensorList);
}

// 覆盖 HandleABCDxABCED2ABCE 中 cubeMathType = g_useFP16 分支（非 DAV_2201/3510 架构）
TEST_F(l2_einsum_test, case_abcd_abced_310_arch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto input1 = TensorDesc({1, 2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto input2 = TensorDesc({1, 2, 3, 5, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "abcd,abced->abce";
    auto out = TensorDesc({1, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// 覆盖 CheckAxB2AB 中 output dim0 mismatch 分支
TEST_F(l2_einsum_test, case_axb2ab_out_dim0_mismatch)
{
    auto input1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "a,b->ab";
    auto out = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 覆盖 CheckAxB2AB 中 output dim1 mismatch 分支
TEST_F(l2_einsum_test, case_axb2ab_out_dim1_mismatch)
{
    auto input1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "a,b->ab";
    auto out = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 覆盖 CheckAxB2AB 中 tensor0 含 0-dim 分支
TEST_F(l2_einsum_test, case_axb2ab_empty_tensor0)
{
    auto input1 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "a,b->ab";
    auto out = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 覆盖 CheckAxB2AB 中 tensor1 dim0 == 0 分支
TEST_F(l2_einsum_test, case_axb2ab_empty_tensor1)
{
    auto input1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto input2 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensorListDesc = TensorListDesc({input1, input2});
    auto equation = "a,b->ab";
    auto out = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut0 = OP_API_UT(aclnnEinsum, INPUT(tensorListDesc, equation), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut0.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

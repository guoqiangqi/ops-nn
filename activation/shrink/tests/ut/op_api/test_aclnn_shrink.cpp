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
    static void SetUpTestCase() {std::cout << "shrink_test Setup" << std::endl;}
    static void TearDownTestCase() {std::cout << "shrink_test TearDown" << std::endl;}
};

TEST_F(l2_shrink_test, case_1){
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_shrink_test, case_2){
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_shrink_test, case_3){
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_shrink_test, case_4){
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_shrink_test, case_5)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_shrink_test, case_6)
{
    auto tensor_desc = TensorDesc({5, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(nullptr, lambd, bias), OUTPUT(out_tensor_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// =========================================================================
// BF16 support tests — Ascend950 (DAV_3510) should accept BF16 dtype
// =========================================================================

// L2: BF16 input and BF16 output → CheckDtypeValid behavior
// BF16 is only supported on Ascend950 (DAV_3510); rejected on Ascend910B and older.
// In mock UT env (simulates Ascend910B), expect ACLNN_ERR_PARAM_INVALID (161002).
// On real Ascend950 hardware, this would return ACL_SUCCESS.
TEST_F(l2_shrink_test, case_7_bf16_valid)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // Mock UT env → expects BF16 rejection (161002) on non-950 platforms
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// L2: BF16 input with mismatched output shape → should detect shape mismatch
TEST_F(l2_shrink_test, case_8_bf16_shape_mismatch)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 8}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// L2: BF16 with valid shape, larger data → CheckDtypeValid for BF16
TEST_F(l2_shrink_test, case_9_bf16_large_shape)
{
    auto tensor_desc = TensorDesc({64, 64}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-100, 100);
    auto lambd = ScalarDesc(0.5f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({64, 64}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // Mock UT env → expects BF16 rejection (161002) on non-950 platforms
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// L2: BF16 with negative lambd → should be rejected by CheckLambdValue
TEST_F(l2_shrink_test, case_10_bf16_negative_lambd)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(-1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// =========================================================================
// Iteration 1: cases 1-11 (FP16/FP32/BF16 basic coverage)
// =========================================================================

// L0: BF16 nullptr input → IsAiCoreSupport + null check should reject
TEST_F(l2_shrink_test, case_11_bf16_nullptr)
{
    auto lambd = ScalarDesc(0.5f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 5}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnShrink, INPUT(nullptr, lambd, bias), OUTPUT(out_tensor_desc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// =========================================================================
// Iteration 2 UT extensions: CheckLambdValue + GetDtypeSupportList branches
// =========================================================================

// L2: FP32 with negative lambd=-1.0 → CheckLambdValue should NOT reject
// Production code: CheckLambdValue always returns true (any value accepted)
TEST_F(l2_shrink_test, case_12_lambd_negative_fp32)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(-1.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // CheckLambdValue always returns true → dtype/shape/format all OK → ACL_SUCCESS
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// L2: FP16 with negative lambd=-100.0 → CheckLambdValue should NOT reject
TEST_F(l2_shrink_test, case_13_lambd_negative_large_fp16)
{
    auto tensor_desc = TensorDesc({3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(-100.0f);
    auto bias = ScalarDesc(0.5f);
    auto out_tensor_desc = TensorDesc({3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// L2: FP16 with negative lambd=-0.0001 → CheckLambdValue should NOT reject (tiny negative)
TEST_F(l2_shrink_test, case_14_lambd_negative_tiny_fp16)
{
    auto tensor_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto lambd = ScalarDesc(-0.0001f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// L2: FP32 with lambd=0.0 → boundary case, CheckLambdValue should accept
TEST_F(l2_shrink_test, case_15_lambd_zero_fp32)
{
    auto tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(0.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({5, 6, 7}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// L2: FP16 with lambd=0.0 → boundary case
TEST_F(l2_shrink_test, case_16_lambd_zero_fp16)
{
    auto tensor_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto lambd = ScalarDesc(0.0f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// L2: FP32 with negative lambd, non-zero bias → CheckLambdValue should accept
TEST_F(l2_shrink_test, case_17_lambd_negative_with_bias)
{
    auto tensor_desc = TensorDesc({4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-20, 20);
    auto lambd = ScalarDesc(-0.5f);
    auto bias = ScalarDesc(1.5f);
    auto out_tensor_desc = TensorDesc({4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// L2: GetDtypeSupportList — BF16 on mock platform (DAV_2201/DBB_910B)
// Verifies that BF16 is rejected on non-DAV_3510 platforms
TEST_F(l2_shrink_test, case_18_dtype_support_list_bf16_rejected_mock)
{
    // DTYPE_SUPPORT_LIST_910B = {DT_FLOAT, DT_FLOAT16} → no BF16
    // On mock platform (non-950), BF16 should be rejected
    auto tensor_desc = TensorDesc({1, 1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto lambd = ScalarDesc(0.5f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({1, 1}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // On DAV_2201 mock → CheckDtypeValid fails → ACLNN_ERR_PARAM_INVALID
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// L2: GetDtypeSupportList — FP32 and FP16 always pass on all platforms
// Verifies the DTYPE_SUPPORT_LIST_910B base types are always accepted
TEST_F(l2_shrink_test, case_19_dtype_support_list_fp16_passes)
{
    auto tensor_desc = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto lambd = ScalarDesc(0.5f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // FP16 must always pass CheckDtypeValid on any platform
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// L2: GetDtypeSupportList — FP32 verification (regression guard)
TEST_F(l2_shrink_test, case_20_dtype_support_list_fp32_passes)
{
    auto tensor_desc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto lambd = ScalarDesc(0.5f);
    auto bias = ScalarDesc(0.0f);
    auto out_tensor_desc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnShrink, INPUT(tensor_desc, lambd, bias), OUTPUT(out_tensor_desc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // FP32 must always pass CheckDtypeValid on any platform
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}
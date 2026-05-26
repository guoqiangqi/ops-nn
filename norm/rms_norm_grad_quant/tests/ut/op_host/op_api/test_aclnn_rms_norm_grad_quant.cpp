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

#include "../../../../op_host/op_api/aclnn_rms_norm_grad_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_rms_norm_grad_quant_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "rms_norm_grad_quant_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "rms_norm_grad_quant_test TearDown" << endl;
    }
};

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_no_quant_001)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;
    int64_t dstType = 1; // ACL_FLOAT16

    auto ut = OP_API_UT(
        aclnnRmsNormGradQuant,
        INPUT(
            tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma,
            nullptr, nullptr, quantMode, divMode, dstType,
            tensor_desc_dx, tensor_desc_dgamma),
        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_bf16_no_quant_002)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;
    int64_t dstType = 27; // ACL_BF16

    auto ut = OP_API_UT(
        aclnnRmsNormGradQuant,
        INPUT(
            tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma,
            nullptr, nullptr, quantMode, divMode, dstType,
            tensor_desc_dx, tensor_desc_dgamma),
        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_quant_hifloat8_003)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_zero_point_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;
    int64_t dstType = 34; // ACL_HIFLOAT8

    auto ut = OP_API_UT(
        aclnnRmsNormGradQuant,
        INPUT(
            tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma,
            tensor_desc_scales_x, tensor_desc_zero_point_x, quantMode, divMode, dstType,
            tensor_desc_dx, tensor_desc_dgamma),
        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_bf16_quant_hifloat8_004)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_zero_point_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;
    int64_t dstType = 34; // ACL_HIFLOAT8

    auto ut = OP_API_UT(
        aclnnRmsNormGradQuant,
        INPUT(
            tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma,
            tensor_desc_scales_x, tensor_desc_zero_point_x, quantMode, divMode, dstType,
            tensor_desc_dx, tensor_desc_dgamma),
        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_quant_int8_005)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_zero_point_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;
    int64_t dstType = 2; // ACL_INT8

    auto ut = OP_API_UT(
        aclnnRmsNormGradQuant,
        INPUT(
            tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma,
            tensor_desc_scales_x, tensor_desc_zero_point_x, quantMode, divMode, dstType,
            tensor_desc_dx, tensor_desc_dgamma),
        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_quant_int8_div_mode_false_006)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_zero_point_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = false;
    int64_t dstType = 2; // ACL_INT8

    auto ut = OP_API_UT(
        aclnnRmsNormGradQuant,
        INPUT(
            tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma,
            tensor_desc_scales_x, tensor_desc_zero_point_x, quantMode, divMode, dstType,
            tensor_desc_dx, tensor_desc_dgamma),
        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_float32_no_quant_007)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;
    int64_t dstType = 0; // ACL_FLOAT

    auto ut = OP_API_UT(
        aclnnRmsNormGradQuant,
        INPUT(
            tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma,
            nullptr, nullptr, quantMode, divMode, dstType,
            tensor_desc_dx, tensor_desc_dgamma),
        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

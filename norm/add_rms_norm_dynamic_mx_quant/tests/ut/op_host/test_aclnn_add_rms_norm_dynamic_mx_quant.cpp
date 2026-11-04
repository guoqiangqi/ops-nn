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
#include <limits>
#include <vector>

#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_add_rms_norm_dynamic_mx_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include "opdev/platform.h"

using namespace std;

class l2_add_rms_norm_dynamic_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_dynamic_mx_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_dynamic_mx_quant_test TearDown" << endl; }
};

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_001)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 35;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, nullptr, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_003)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_004)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 40;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_005)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT4_E1M2, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 41;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_006)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("floor");
    int64_t dst_type = 40;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_007)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 1;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_008)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = false;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_009)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            128,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            128,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_010)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({2, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({2, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            32,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({2, 32}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({2, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({2, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, nullptr, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_011)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({1, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({1, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 35;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_case_012)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({16, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({16, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({16, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// V2 interface with x3 present (x = x3 + x1 + x2)
TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_v2_x3_case_001)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x3 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, tensor_desc_x3,
                              epsilon, scale_alg, round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// V2 interface with x3 present, bf16, fp4 output
TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_v2_x3_case_002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x3 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 40;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, tensor_desc_x3,
                              epsilon, scale_alg, round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// V2 interface with x3 present, output_rstd=false
TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_v2_x3_case_003)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x3 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 35;
    bool output_rstd = false;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, nullptr, tensor_desc_x3, epsilon,
                              scale_alg, round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// V2 interface with x3=nullptr (fallback to V1 behavior)
TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_v2_x3_nullptr_case_004)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, nullptr, epsilon,
                              scale_alg, round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// V2 interface with x3 present, fp4_e1m2, round_mode=floor
TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_v2_x3_case_005)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x3 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT4_E1M2, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("floor");
    int64_t dst_type = 41;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, tensor_desc_x3,
                              epsilon, scale_alg, round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// V2 interface with x3 present, scale_alg=1 (cuBLAS)
TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_v2_x3_case_006)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x3 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 1;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_beta, tensor_desc_x3,
                              epsilon, scale_alg, round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// V2 interface with both beta=nullptr and x3=nullptr (fallback to V1 behavior)
TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_v2_beta_null_x3_null_case)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y_out = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x_out = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_mxscale_out = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd_out = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-5;
    int64_t scale_alg = 0;
    char* round_mode = const_cast<char*>("rint");
    int64_t dst_type = 36;
    bool output_rstd = true;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, nullptr, nullptr, epsilon, scale_alg,
                              round_mode, dst_type, output_rstd),
                        OUTPUT(tensor_desc_y_out, tensor_desc_x_out, tensor_desc_mxscale_out, tensor_desc_rstd_out));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

namespace {
struct EmptyValidationCase {
    // x1, x2, gamma, beta, x3, yOut, xOut, mxscaleOut, rstdOut.
    std::array<TensorDesc, 9> tensors = {
        TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND),    TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND),
        TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND),
        TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND)};
    int64_t scaleAlg = 0;
    int64_t dstType = 36;
    const char* roundMode = "rint";
    bool outputRstd = true;
};

void CheckEmptyValidationCase(const EmptyValidationCase& test, bool v2, aclnnStatus expected)
{
    const auto& t = test.tensors;
    uint64_t workspaceSize = 1;
    if (v2) {
        auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuantV2,
                            INPUT(t[0], t[1], t[2], t[3], t[4], 1e-6, test.scaleAlg, const_cast<char*>(test.roundMode),
                                  test.dstType, test.outputRstd),
                            OUTPUT(t[5], t[6], t[7], t[8]));
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    } else {
        auto ut = OP_API_UT(aclnnAddRmsNormDynamicMxQuant,
                            INPUT(t[0], t[1], t[2], t[3], 1e-6, test.scaleAlg, const_cast<char*>(test.roundMode),
                                  test.dstType, test.outputRstd),
                            OUTPUT(t[5], t[6], t[7], t[8]));
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    }
    if (expected == ACLNN_SUCCESS) {
        EXPECT_EQ(workspaceSize, 0U);
    }
}
} // namespace

class l2_add_rms_norm_dynamic_mx_quant_empty_test : public testing::TestWithParam<bool> {};

TEST_P(l2_add_rms_norm_dynamic_mx_quant_empty_test, rejects_invalid_dtype)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (size_t index : {0U, 1U, 2U, 3U, 5U, 6U, 7U, 8U}) {
        SCOPED_TRACE(index);
        EmptyValidationCase test;
        const std::vector<int64_t> shape = index == 2 || index == 3 ? std::vector<int64_t>{64} :
                                           index == 7               ? std::vector<int64_t>{0, 1, 2} :
                                           index == 8               ? std::vector<int64_t>{0, 1} :
                                                                      std::vector<int64_t>{0, 64};
        test.tensors[index] = TensorDesc(shape, ACL_INT32, ACL_FORMAT_ND);
        CheckEmptyValidationCase(test, GetParam(), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(l2_add_rms_norm_dynamic_mx_quant_empty_test, rejects_invalid_shape)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (size_t index : {1U, 2U, 3U, 5U, 6U, 7U, 8U}) {
        SCOPED_TRACE(index);
        EmptyValidationCase test;
        test.tensors[index].ViewDims({1});
        CheckEmptyValidationCase(test, GetParam(), ACLNN_ERR_PARAM_INVALID);
    }
    EmptyValidationCase scalarGamma;
    scalarGamma.tensors[2].ViewDims({});
    CheckEmptyValidationCase(scalarGamma, GetParam(), ACLNN_ERR_PARAM_INVALID);
    EmptyValidationCase scalarBeta;
    scalarBeta.tensors[3].ViewDims({});
    CheckEmptyValidationCase(scalarBeta, GetParam(), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(l2_add_rms_norm_dynamic_mx_quant_empty_test, rejects_invalid_quant_attributes)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (int64_t scaleAlg : {-1, 2}) {
        EmptyValidationCase test;
        test.scaleAlg = scaleAlg;
        CheckEmptyValidationCase(test, GetParam(), ACLNN_ERR_PARAM_INVALID);
    }
    for (int64_t dstType : {int64_t{35}, int64_t{34}, (int64_t{1} << 32) + 36, std::numeric_limits<int64_t>::max()}) {
        EmptyValidationCase test;
        test.dstType = dstType;
        CheckEmptyValidationCase(test, GetParam(), ACLNN_ERR_PARAM_INVALID);
    }
    for (const char* roundMode : {"floor", "round", "invalid", ""}) {
        EmptyValidationCase test;
        test.roundMode = roundMode;
        CheckEmptyValidationCase(test, GetParam(), ACLNN_ERR_PARAM_INVALID);
    }
    EmptyValidationCase nullRoundMode;
    nullRoundMode.roundMode = nullptr;
    CheckEmptyValidationCase(nullRoundMode, GetParam(), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(l2_add_rms_norm_dynamic_mx_quant_empty_test, fp4_attributes_and_odd_tail)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (auto dtype : {ACL_FLOAT4_E2M1, ACL_FLOAT4_E1M2}) {
        EmptyValidationCase test;
        test.dstType = static_cast<int64_t>(dtype);
        test.tensors[5] = TensorDesc({0, 64}, dtype, ACL_FORMAT_ND);
        for (const char* roundMode : {"rint", "floor", "round"}) {
            test.roundMode = roundMode;
            CheckEmptyValidationCase(test, GetParam(), ACLNN_SUCCESS);
        }
        test.scaleAlg = 1;
        CheckEmptyValidationCase(test, GetParam(), ACLNN_ERR_PARAM_INVALID);
        test.scaleAlg = 0;
        for (size_t index : {0U, 1U, 4U, 5U, 6U}) {
            test.tensors[index].ViewDims({0, 33});
        }
        test.tensors[2].ViewDims({33});
        test.tensors[3].ViewDims({33});
        CheckEmptyValidationCase(test, GetParam(), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(l2_add_rms_norm_dynamic_mx_quant_empty_test, valid_empty_optional_and_disabled_rstd)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    EmptyValidationCase test;
    CheckEmptyValidationCase(test, GetParam(), ACLNN_SUCCESS);
    test.tensors[3] = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    CheckEmptyValidationCase(test, GetParam(), ACLNN_SUCCESS);
    test.outputRstd = false;
    test.tensors[8] = TensorDesc({}, ACL_INT32, ACL_FORMAT_ND);
    CheckEmptyValidationCase(test, GetParam(), ACLNN_SUCCESS);
    test.scaleAlg = 1;
    CheckEmptyValidationCase(test, GetParam(), ACLNN_SUCCESS);
}

TEST_P(l2_add_rms_norm_dynamic_mx_quant_empty_test, rank_limit_and_multidimensional_empty_batch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (size_t rank : {3U, 7U, 8U}) {
        SCOPED_TRACE(rank);
        EmptyValidationCase test;
        std::vector<int64_t> shape(rank, 1);
        shape[rank - 2] = 0;
        shape.back() = 65;
        for (size_t index : {0U, 1U, 4U, 5U, 6U}) {
            test.tensors[index].ViewDims(shape);
        }
        test.tensors[2].ViewDims({65});
        test.tensors[3].ViewDims({65});
        shape.back() = 1;
        test.tensors[8].ViewDims(shape);
        shape.back() = 2;
        shape.push_back(2);
        test.tensors[7].ViewDims(shape);
        CheckEmptyValidationCase(test, GetParam(), rank <= 7 ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(l2_add_rms_norm_dynamic_mx_quant_empty_test, non_regbase_empty_path_is_unchanged)
{
    for (auto soc : {op::SocVersion::ASCEND910, op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93,
                     op::SocVersion::ASCEND310, op::SocVersion::ASCEND310P, op::SocVersion::ASCEND310B}) {
        op::SocVersionManager versionManager(soc);
        EmptyValidationCase test;
        test.tensors[5] = TensorDesc({0, 32}, ACL_INT32, ACL_FORMAT_ND);
        test.scaleAlg = 2;
        // Preserve the previous shortcut on unsupported non-RegBase products.
        // This is a compatibility check, not a claim of operator support there.
        CheckEmptyValidationCase(test, GetParam(), ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_dynamic_mx_quant_test, ascend950_empty_v2_x3_is_validated)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    EmptyValidationCase test;
    test.tensors[4] = TensorDesc({0, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    CheckEmptyValidationCase(test, true, ACLNN_ERR_PARAM_INVALID);
    test.tensors[4] = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    CheckEmptyValidationCase(test, true, ACLNN_ERR_PARAM_INVALID);
}

INSTANTIATE_TEST_SUITE_P(aclnn_versions, l2_add_rms_norm_dynamic_mx_quant_empty_test, testing::Bool());

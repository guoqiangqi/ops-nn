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

#include "../../../op_host/op_api/aclnn_rms_norm_dynamic_mx_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include "opdev/platform.h"

using namespace std;

constexpr int64_t GE_DT_FLOAT8_E5M2 = 35;
constexpr int64_t GE_DT_FLOAT8_E4M3FN = 36;
constexpr int64_t GE_DT_FLOAT4_E2M1 = 40;
constexpr int64_t GE_DT_FLOAT4_E1M2 = 41;

class l2_rms_norm_dynamic_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "rms_norm_dynamic_mx_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "rms_norm_dynamic_mx_quant_test TearDown" << endl; }
};

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_null_round_mode_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = nullptr;
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e5m2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E5M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp4_e2m1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT4_E2M1;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp4_e1m2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E1M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT4_E1M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_bf16_fp8_e4m3fn)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_bf16_fp8_e5m2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E5M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_bf16_fp4_e2m1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT4_E2M1;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_bf16_fp4_e1m2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E1M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT4_E1M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_with_beta)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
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
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, tensor_desc_beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_no_rstd)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = false;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_scale_alg_1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 1;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e5m2_scale_alg_1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 1;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E5M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp4_e2m1_floor)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("floor");
    int64_t dstType = GE_DT_FLOAT4_E2M1;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp4_e2m1_round)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("round");
    int64_t dstType = GE_DT_FLOAT4_E2M1;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp4_e1m2_floor)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E1M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("floor");
    int64_t dstType = GE_DT_FLOAT4_E1M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp4_e1m2_round)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT4_E1M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("round");
    int64_t dstType = GE_DT_FLOAT4_E1M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_large_shape)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({256, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            256,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({256, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({256, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({256, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_3d)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({4, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            4,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({4, 3, 4}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({4, 3, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({4, 3, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_4d)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({2, 3, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            5,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({2, 3, 4, 5}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({2, 3, 4, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({2, 3, 4, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_unaligned)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({33, 17}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            17,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({33, 17}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({33, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({33, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_fp16_fp8_e4m3fn_single_element)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            1,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== 空Tensor场景 ====================
// 空进空出（x非尾轴为0）：参数合法时直接返回成功
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_returns_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x=(0, 64)：首维为0，全输出为空（空进空出）
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// 空进非空出（x尾轴为0且outputRstd=true）：走kernel空模板（REDUCE_EMPTY），rstd填NaN
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_last_dim_rstd_kernel_template)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x=(9, 0)：尾轴为0，y/mxscale为空，rstd=(9,1)非空 → 空进非空出
    auto tensor_desc_x = TensorDesc({9, 0}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({0}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({0}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({9, 0}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({9, 0, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({9, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E5M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, tensor_desc_beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 空进空出 + 非法gamma dtype：应报参数错误，不能因空静默成功
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_illegal_gamma_dtype_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x为BF16时，gamma须为BF16（与x一致）或FLOAT；gamma为FLOAT16 → 非法
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + x非法dtype（DOUBLE不在支持列表）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_illegal_x_dtype_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + yOut shape与x不一致：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_y_shape_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    // yOut=(8, 64)与x=(0, 64)不一致 → 非法
    auto tensor_desc_y = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + mxscaleOut shape非法：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_mxscale_shape_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // mxscaleOut应为(0, 1, 2)，这里给(0, 2, 2) → 非法
    auto tensor_desc_mxscale = TensorDesc({0, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + 非法round_mode（fp8仅支持rint）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_illegal_round_mode_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    // y为fp8时仅支持rint，floor非法
    char* roundMode = const_cast<char*>("floor");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + dstType与yOut dtype不匹配：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_dst_type_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    // yOut为E4M3FN(36)，但dstType给35(E5M2) → 不匹配
    int64_t dstType = GE_DT_FLOAT8_E5M2;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + outputRstd=true时rstdOut shape非法（尾维不为1）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_rstd_shape_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    // rstdOut应为(0, 1)，这里给(0, 2) → 非法
    auto tensor_desc_rstd = TensorDesc({0, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + beta dtype与gamma不一致：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_beta_dtype_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    // gamma为FLOAT16时beta应为FLOAT16，这里给BF16 → 非法
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, tensor_desc_beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + beta维度与x尾轴不一致：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_beta_dim_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    // beta维度应为64（x尾轴），这里给128 → 非法
    auto tensor_desc_beta = TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, tensor_desc_beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + gamma rank不为1：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_gamma_wrong_dimension_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x用3维保证空维检测循环能进入（循环次数=x rank-gamma rank，gamma须为1维才不会抵消）
    auto tensor_desc_x = TensorDesc({0, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    // gamma应为1维，这里给2维 → 非法
    auto tensor_desc_gamma = TensorDesc({1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 1, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + x rank超上限（8维）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_x_rank_exceeds_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x为8维（上限7维），首维为0触发空进空出分支 → rank校验应先报错
    auto tensor_desc_x = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + x rank恰为上边界（7维）：合法应直接返回成功——锁住上边界接受侧，
// 防止比较符 off-by-one（> 误写 >=）导致 rank=7 空输入被误拒
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_x_rank7_boundary_returns_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x为7维（上边界合法），首维为0触发空进空出分支，其余参数合法 → 成功
    auto tensor_desc_x = TensorDesc({0, 1, 1, 1, 1, 1, 66}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({66}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 1, 1, 1, 1, 1, 66}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 1, 1, 1, 1, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// 空进空出 + mxscaleOut rank错误（应为x rank+1）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_mxscale_rank_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // mxscaleOut rank应为3（x rank 2 + 1），这里给2维 → 非法
    auto tensor_desc_mxscale = TensorDesc({0, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + y为fp4时scaleAlg=1（fp4仅支持cublas方案以外的0）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_fp4_scale_alg_1_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    // y为fp4时scale_alg仅支持0，这里给1 → 非法
    int64_t scaleAlg = 1;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT4_E2M1;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + mxscaleOut dtype非法：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_mxscale_dtype_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // mxscaleOut应为FLOAT8_E8M0，这里给FLOAT → 非法
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + yOut dtype非法（FLOAT不在支持列表）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_y_dtype_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    // yOut应为fp4/fp8量化类型，这里给FLOAT → 非法
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + outputRstd=true时rstdOut dtype非法：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_rstd_dtype_mismatch_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    // rstdOut应为FLOAT，这里给FLOAT16 → 非法
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT16, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + 非法scaleAlg（不在{0,1}）：应报参数错误
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_illegal_scale_alg_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    // scale_alg仅支持0或1，这里给2 → 非法
    int64_t scaleAlg = 2;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + 合法参数组合（带beta、fp4、round模式）：校验通过后应直接返回成功
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_fp4_with_beta_returns_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("floor");
    int64_t dstType = GE_DT_FLOAT4_E2M1;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, tensor_desc_beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// 空进空出 + outputRstd=false（rstdOut为无效输出，不校验其dtype/shape）：应直接返回成功
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_no_rstd_returns_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    // outputRstd=false时rstdOut为无效输出，传空占位
    auto tensor_desc_rstd = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = false;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// 空进空出 + outputRstd=false + 尾轴为0（x=(3,0)全输出为空）：也应直接返回成功，不进kernel
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_last_dim_no_rstd_returns_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x=(3,0)：尾轴为0，outputRstd=false时rstd也是无效输出，全输出为空 → 空进空出
    auto tensor_desc_x = TensorDesc({3, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({3, 0}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({3, 0, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = false;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// 空进空出 + outputRstd=false + 尾轴为0 + 非法gamma长度：仍应报参数错误（空进空出不豁免校验）
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_last_dim_no_rstd_illegal_gamma_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({3, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    // gamma长度应为0（x尾轴），这里给128 → 非法
    auto tensor_desc_gamma = TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({3, 0}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({3, 0, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = false;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 空进空出 + 一维x=(0,)（首维即尾轴为0，outputRstd=false）：全输出为空，直接返回成功
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_1d_no_rstd_returns_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = false;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// 空进空出 + x含负维度：应报参数错误（负轴长是非法输入）
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_empty_outer_dim_negative_dim_returns_error)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x=(0,-1,64) 含负维度 → 非法（负值仅作为unknown dim标记，aclnn入参须非负）
    auto tensor_desc_x = TensorDesc({0, -1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, -1, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, -1, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, -1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 非regbase平台（ASCEND910B）空进空出：空输入保持原有成功早返回行为，
// 不执行regbase专属的参数校验（兼容性契约：非regbase产品零影响）。
// 断言原有精确行为：ACLNN_SUCCESS + workspaceSize==0
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend910b_case_empty_input_keeps_legacy_behavior)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    // 非零哨兵初始化，确保"仍为零工作区"是被代码设置的而非初值巧合
    uint64_t workspace_size = 0xDEADBEEF;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // 原有契约：非regbase空输入成功早返回，workspace 为 0
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

// 非regbase平台（ASCEND910B）尾轴为0+outputRstd=false：原有判定只扫非尾轴维度，
// 此组合不触发早返回、继续走计算链——覆盖尾轴空维在非regbase下的行为。
// （既有910B用例都用x=(0,64)即首维空，新旧判定均早返回，覆盖不到尾轴空维差异）
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend910b_case_last_dim_zero_no_rstd_keeps_compute_path)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    // x=(3,0)：尾轴为0且非尾轴无空维——原有判定不早返回，走 Contiguous+Compute
    auto tensor_desc_x = TensorDesc({3, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({3, 0}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({3, 0, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = false;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    uint64_t workspace_size = 0xDEADBEEF;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // 非regbase尾轴空维不早返回，走 Contiguous+Compute 链。桩环境局限：计算链对空Tensor
    // 的stub同样返回SUCCESS，UT层无法区分"早返回"与"计算链空跑"两条路径（分流正确性由
    // 主文件判定条件保证：非regbase下仅nonLastDimZero触发早返回，x=(3,0)不满足）。
    // 此处断言与既有行为一致的最终结果。
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    (void)workspace_size;
}

// 非regbase平台（ASCEND910B）空进空出+非法gamma dtype：基线无dtype校验（校验仅regbase生效），
// 空输入仍按基线成功早返回——IsRegbase()==false 时新校验零可见
TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend910b_case_empty_input_illegal_dtype_not_rejected_by_new_check)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    // 非法dtype组合：x为FP16时gamma应为FP16或FP32，给INT32（基线上该组合同样成功——无校验）
    auto tensor_desc_gamma = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({0, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    double epsilon = 1e-6;
    int64_t scaleAlg = 0;
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(tensor_desc_x, tensor_desc_gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd),
        OUTPUT(tensor_desc_y, tensor_desc_mxscale, tensor_desc_rstd));

    // 非零哨兵初始化
    uint64_t workspace_size = 0xDEADBEEF;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // 基线契约：非regbase不执行新增校验（即使dtype非法），空输入成功+零workspace
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0);
}

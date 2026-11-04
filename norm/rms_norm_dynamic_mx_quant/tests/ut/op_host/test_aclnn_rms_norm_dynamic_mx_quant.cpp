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
#include <functional>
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

TEST_F(l2_rms_norm_dynamic_mx_quant_test, ascend950_case_bf16_fp8_e4m3fn_large_shape)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x = TensorDesc({1024}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            1024,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y = TensorDesc({1024}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_mxscale = TensorDesc({16, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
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

namespace {
struct EmptyValidationCase {
    std::string name;
    std::array<std::vector<int64_t>, 6> shapes = {{{0, 64}, {64}, {64}, {0, 64}, {0, 1, 2}, {0, 1}}};
    std::array<aclDataType, 6> dtypes = {ACL_FLOAT16,       ACL_FLOAT16,     ACL_FLOAT16,
                                         ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, ACL_FLOAT};
    int64_t scaleAlg = 0;
    std::string roundMode = "rint";
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;
};

aclnnStatus RunEmptyValidationCase(const EmptyValidationCase& c, uint64_t* workspaceSize)
{
    auto x = TensorDesc(c.shapes[0], c.dtypes[0], ACL_FORMAT_ND);
    auto gamma = TensorDesc(c.shapes[1], c.dtypes[1], ACL_FORMAT_ND);
    auto beta = TensorDesc(c.shapes[2], c.dtypes[2], ACL_FORMAT_ND);
    auto y = TensorDesc(c.shapes[3], c.dtypes[3], ACL_FORMAT_ND);
    auto scale = TensorDesc(c.shapes[4], c.dtypes[4], ACL_FORMAT_ND);
    auto rstd = TensorDesc(c.shapes[5], c.dtypes[5], ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(x, gamma, beta, 1e-6, c.scaleAlg, const_cast<char*>(c.roundMode.c_str()), c.dstType, c.outputRstd),
        OUTPUT(y, scale, rstd));
    return ut.TestGetWorkspaceSize(workspaceSize);
}

std::vector<EmptyValidationCase> InvalidEmptyCases()
{
    std::vector<EmptyValidationCase> cases;
    const auto add = [&](const char* name, const std::function<void(EmptyValidationCase&)>& update) {
        EmptyValidationCase c;
        c.name = name;
        update(c);
        cases.push_back(c);
    };
    add("x_dtype", [](auto& c) { c.dtypes[0] = ACL_FLOAT; });
    add("gamma_dtype", [](auto& c) { c.dtypes[1] = ACL_BF16; });
    add("beta_dtype", [](auto& c) { c.dtypes[2] = ACL_FLOAT; });
    add("beta_empty", [](auto& c) { c.shapes[2] = {0}; });
    add("gamma_shape", [](auto& c) { c.shapes[1] = {63}; });
    add("gamma_scalar", [](auto& c) { c.shapes[1] = {}; });
    add("gamma_rank", [](auto& c) {
        c.shapes[0] = {0, 1, 64};
        c.shapes[1] = {1, 64};
    });
    add("beta_rank", [](auto& c) { c.shapes[2] = {1, 64}; });
    add("y_dtype", [](auto& c) { c.dtypes[3] = ACL_INT32; });
    add("y_shape", [](auto& c) { c.shapes[3] = {0, 63}; });
    add("scale_dtype", [](auto& c) { c.dtypes[4] = ACL_FLOAT; });
    add("scale_shape", [](auto& c) { c.shapes[4] = {0, 2, 2}; });
    add("rstd_dtype", [](auto& c) { c.dtypes[5] = ACL_FLOAT16; });
    add("rstd_nonempty", [](auto& c) { c.shapes[5] = {1, 1}; });
    add("dst_type", [](auto& c) { c.dstType = GE_DT_FLOAT8_E5M2; });
    add("dst_type_overflow", [](auto& c) { c.dstType += (int64_t{1} << 32); });
    add("scale_alg", [](auto& c) { c.scaleAlg = 2; });
    add("round_mode", [](auto& c) { c.roundMode = "invalid"; });
    add("fp8_floor", [](auto& c) { c.roundMode = "floor"; });
    add("fp4_alg1", [](auto& c) {
        c.dtypes[3] = ACL_FLOAT4_E2M1;
        c.dstType = GE_DT_FLOAT4_E2M1;
        c.scaleAlg = 1;
    });
    add("fp4_odd", [](auto& c) {
        c.shapes = {{{0, 65}, {65}, {65}, {0, 65}, {0, 2, 2}, {0, 1}}};
        c.dtypes[3] = ACL_FLOAT4_E1M2;
        c.dstType = GE_DT_FLOAT4_E1M2;
    });
    add("x_rank8", [](auto& c) { c.shapes[0] = {0, 1, 1, 1, 1, 1, 1, 64}; });
    add("x_negative_dim", [](auto& c) { c.shapes[0] = {0, -1, 64}; });
    return cases;
}

class EmptyRmsNormDynamicMxQuantTest : public testing::TestWithParam<EmptyValidationCase> {};

TEST_P(EmptyRmsNormDynamicMxQuantTest, rejects_invalid_regbase_batch_empty)
{
    // Exercise the common API guard for each architecture in IsRegbase(), without claiming device coverage.
    for (int arch : {3510, 5102, 9201, 9202, 5162}) {
        // Numeric architecture IDs also work with SDK headers predating the newer enum names.
        op::NpuArchManager archManager(static_cast<NpuArch>(arch));
        SCOPED_TRACE(static_cast<int>(arch));
        uint64_t workspaceSize = 123;
        EXPECT_EQ(RunEmptyValidationCase(GetParam(), &workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(EmptyRmsNormDynamicMxQuantTest, preserves_non_regbase_early_return)
{
    // Compatibility of the shared L2 entry only; no non-regbase kernel is invoked.
    for (auto soc : {op::SocVersion::ASCEND910, op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93,
                     op::SocVersion::ASCEND310P}) {
        op::SocVersionManager versionManager(soc);
        SCOPED_TRACE(static_cast<int>(soc));
        uint64_t workspaceSize = 123;
        EXPECT_EQ(RunEmptyValidationCase(GetParam(), &workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(BatchEmpty, EmptyRmsNormDynamicMxQuantTest, testing::ValuesIn(InvalidEmptyCases()),
                         [](const testing::TestParamInfo<EmptyValidationCase>& info) { return info.param.name; });
} // namespace

TEST_F(l2_rms_norm_dynamic_mx_quant_test, valid_batch_empty_dtype_attr_combinations)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (auto xDtype : {ACL_FLOAT16, ACL_BF16}) {
        for (auto gammaDtype : {xDtype, ACL_FLOAT}) {
            for (auto dst : {GE_DT_FLOAT8_E4M3FN, GE_DT_FLOAT8_E5M2, GE_DT_FLOAT4_E2M1, GE_DT_FLOAT4_E1M2}) {
                for (auto mode : {"rint", "round", "floor"}) {
                    const bool fp4 = dst == GE_DT_FLOAT4_E2M1 || dst == GE_DT_FLOAT4_E1M2;
                    if (!fp4 && std::string(mode) != "rint") {
                        continue;
                    }
                    for (int64_t alg = 0; alg <= (fp4 ? 0 : 1); ++alg) {
                        EmptyValidationCase c;
                        c.dtypes = {xDtype,          gammaDtype, gammaDtype, static_cast<aclDataType>(dst),
                                    ACL_FLOAT8_E8M0, ACL_FLOAT};
                        c.dstType = dst;
                        c.scaleAlg = alg;
                        c.roundMode = mode;
                        uint64_t workspaceSize = 123;
                        EXPECT_EQ(RunEmptyValidationCase(c, &workspaceSize), ACLNN_SUCCESS);
                        EXPECT_EQ(workspaceSize, 0U);
                    }
                }
            }
        }
    }
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, valid_batch_empty_ignored_rstd)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    EmptyValidationCase c;
    c.outputRstd = false;
    c.shapes[5] = {1};
    c.dtypes[5] = ACL_INT32;
    uint64_t workspaceSize = 123;
    EXPECT_EQ(RunEmptyValidationCase(c, &workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

TEST_F(l2_rms_norm_dynamic_mx_quant_test, valid_batch_empty_null_optional_tensors)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y = TensorDesc({0, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto scale = TensorDesc({0, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnRmsNormDynamicMxQuant,
        INPUT(x, gamma, nullptr, 1e-6, int64_t{0}, const_cast<char*>("rint"), GE_DT_FLOAT8_E4M3FN, false),
        OUTPUT(y, scale, nullptr));
    uint64_t workspaceSize = 123;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

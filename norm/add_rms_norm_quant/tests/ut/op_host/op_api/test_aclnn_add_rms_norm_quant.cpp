/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#include <array>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_add_rms_norm_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_add_rms_norm_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_quant_test TearDown" << endl; }
};

TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_dyn_001)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1L;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_stc_001)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

//**********************************************************************************************************************
TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_dyn_002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z1 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 16}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 16}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_stc_002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_dyn_003)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z1 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 16}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 16}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_stc_003)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_dyn_004)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z1 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc(
        {
            16,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 16}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 16}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_test, ascend950PR_9589_case_stc_004)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t axis = -1;
    double eps = 1e-5;
    bool divMode = true;

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Ascend 950 支持只有 zeroPoints2、没有 scales2 的场景，第二路 scale 默认为 1。
TEST_F(l2_add_rms_norm_quant_test, ascend950PR_zeroPoints2_only_no_scales2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_z2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, tensor_desc_z2, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_test, dtype_relation_x2_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_test, dtype_relation_scales_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_test, dtype_combination_invalid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// A2（非 RegBase）合法输入正常通过，确保新增校验无误伤
TEST_F(l2_add_rms_norm_quant_test, ascend910B_case_normal_001)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// A2 上 x2 dtype 与 x1 不一致应返回 161002（修复前放行，下游报 561000/561103）
TEST_F(l2_add_rms_norm_quant_test, ascend910B_dtype_relation_x2_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// A2 上 gamma dtype 与 x1 不一致应返回 161002（kernel 按 x1 的 dtype 消费 gamma，修复前静默错误结果）
TEST_F(l2_add_rms_norm_quant_test, ascend910B_dtype_relation_gamma_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// gamma shape 与 x1 尾部维度不一致应返回 161002（修复前静默放行产出错误结果）
TEST_F(l2_add_rms_norm_quant_test, ascend910B_gamma_shape_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// gamma rank 大于 x1 rank 应返回 161002（修复前 tiling 的 xDimNum - gammaDimNum 无符号下溢）
TEST_F(l2_add_rms_norm_quant_test, ascend910B_gamma_rank_exceeds_x1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// y1Out shape 与 x1 不一致应返回 161002（修复前 ViewCopy 返回空指针报 561103）
TEST_F(l2_add_rms_norm_quant_test, ascend910B_y1_shape_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 32}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// x2 shape 与 x1 不一致应返回 161002（kernel 按 x1 布局扁平读 x2，修复前静默错误结果）
TEST_F(l2_add_rms_norm_quant_test, ascend910B_x2_shape_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, -1, 1e-5, true),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

namespace {
struct EmptyQuantCase {
    vector<int64_t> x{0, 16};
    vector<int64_t> x2{0, 16};
    vector<int64_t> gamma{16};
    vector<int64_t> scale{16};
    vector<int64_t> quantParam{16};
    vector<int64_t> y1{0, 16};
    vector<int64_t> y2{0, 16};
    vector<int64_t> sum{0, 16};
    aclDataType xType{ACL_FLOAT16};
    aclDataType yType{ACL_INT8};
    bool hasScale2{true};
    bool hasZero1{false};
    bool hasZero2{false};
};

aclnnStatus RunEmptyQuantCase(const EmptyQuantCase& testCase, uint64_t& workspaceSize)
{
    auto x1 = TensorDesc(testCase.x, testCase.xType, ACL_FORMAT_ND);
    auto x2 = TensorDesc(testCase.x2, testCase.xType, ACL_FORMAT_ND);
    auto gamma = TensorDesc(testCase.gamma, testCase.xType, ACL_FORMAT_ND);
    auto scale = TensorDesc(testCase.scale, ACL_FLOAT, ACL_FORMAT_ND);
    auto optionalScale = TensorDesc(testCase.quantParam, ACL_FLOAT, ACL_FORMAT_ND);
    auto zero = TensorDesc(testCase.quantParam, ACL_FLOAT, ACL_FORMAT_ND);
    auto* scale2 = testCase.hasScale2 ? optionalScale.ToAclTypeRawPtr() : nullptr;
    auto* zero1 = testCase.hasZero1 ? zero.ToAclTypeRawPtr() : nullptr;
    auto* zero2 = testCase.hasZero2 ? zero.ToAclTypeRawPtr() : nullptr;
    auto y1 = TensorDesc(testCase.y1, testCase.yType, ACL_FORMAT_ND);
    auto y2 = TensorDesc(testCase.y2, testCase.yType, ACL_FORMAT_ND);
    auto sum = TensorDesc(testCase.sum, testCase.xType, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnAddRmsNormQuant, INPUT(x1, x2, gamma, scale, scale2, zero1, zero2, -1L, 1e-6, true),
                        OUTPUT(y1, y2, sum));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST_F(l2_add_rms_norm_quant_test, regbase_empty_valid_shapes)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const vector<pair<vector<int64_t>, vector<int64_t>>> shapes = {
        {{0, 16}, {16}}, {{2, 0}, {0}}, {{0, 0}, {0}}, {{2, 0, 16}, {16}}, {{2, 0, 16}, {0, 16}}, {{0}, {0}}};
    for (const auto& shape : shapes) {
        for (auto dtype : {ACL_FLOAT16, ACL_BF16, ACL_FLOAT}) {
            SCOPED_TRACE(::testing::Message() << ::testing::PrintToString(shape.first) << " dtype=" << dtype);
            EmptyQuantCase testCase;
            testCase.x = testCase.x2 = testCase.y1 = testCase.y2 = testCase.sum = shape.first;
            testCase.gamma = testCase.scale = testCase.quantParam = shape.second;
            testCase.xType = dtype;
            uint64_t workspaceSize = 1;
            EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_SUCCESS);
            EXPECT_EQ(workspaceSize, 0U);
        }
    }
}

TEST_F(l2_add_rms_norm_quant_test, regbase_empty_rejects_invalid_relationships)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (int i = 0; i < 9; ++i) {
        SCOPED_TRACE(i);
        EmptyQuantCase testCase;
        switch (i) {
            case 0:
                testCase.x2 = {1, 16};
                break;
            case 1:
                testCase.gamma = {8};
                break;
            case 2:
                testCase.scale = {8};
                break;
            case 3:
                testCase.y1 = {1, 16};
                break;
            case 4:
                testCase.y2 = {1, 16};
                break;
            case 5:
                testCase.sum = {1, 16};
                break;
            case 6:
                testCase.gamma = {};
                break;
            case 7:
                testCase.yType = ACL_FLOAT;
                break;
            case 8:
                testCase.gamma = {1, 1, 16};
                break;
        }
        uint64_t workspaceSize = 0;
        EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_add_rms_norm_quant_test, regbase_nonempty_input_empty_y2_is_not_empty_execution)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    EmptyQuantCase testCase;
    testCase.x = testCase.x2 = testCase.y1 = testCase.sum = {2, 16};
    uint64_t workspaceSize = 0;
    // Both quantization paths are enabled; an empty y2 must not suppress y1/xOut computation.
    EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_test, legacy_empty_validation_is_unchanged)
{
    for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93, op::SocVersion::ASCEND310P}) {
        op::SocVersionManager versionManager(soc);
        EmptyQuantCase testCase;
        uint64_t workspaceSize = 1;
        EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
        testCase.y2 = {1, 16};
        EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_add_rms_norm_quant_test, regbase_empty_optional_quantization_parameters)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (int enabled = 0; enabled < 4; ++enabled) {
        SCOPED_TRACE(enabled);
        EmptyQuantCase testCase;
        testCase.hasScale2 = enabled == 1;
        testCase.hasZero1 = enabled == 2;
        testCase.hasZero2 = enabled == 3;
        uint64_t workspaceSize = 1;
        EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
        // A null optional input is absent; an allocated empty/scalar input is still validated.
        if (enabled != 0) {
            for (const auto& badShape :
                 {vector<int64_t>{0}, vector<int64_t>{8}, vector<int64_t>{},
                  vector<int64_t>{1, 1, 1, 1, 1, 1, 1, 1, 16}, vector<int64_t>{0, 2147483648LL}}) {
                testCase.quantParam = badShape;
                EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
            }
            // An empty optional input must also be validated when x1 is nonempty.
            testCase.quantParam = {0};
            testCase.x = testCase.x2 = testCase.y1 = testCase.y2 = testCase.sum = {2, 16};
            EXPECT_EQ(RunEmptyQuantCase(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
        }
    }
    EmptyQuantCase rankAlias;
    rankAlias.scale = rankAlias.quantParam = {1, 16};
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunEmptyQuantCase(rankAlias, workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

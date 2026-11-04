/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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

#include "../../../../op_host/op_api/aclnn_add_rms_norm_dynamic_quant_v2.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include "opdev/platform.h"

using namespace std;

class l2_add_rms_norm_dynamic_quant_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_dynamic_quant_v2_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_dynamic_quant_v2_test TearDown" << endl; }
};

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend910B_case_001)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    double eps = 1e-5;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend910B_case_002)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    double eps = 1e-5;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend910B_case_003)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    double eps = 1e-5;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend910B_case_004)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    double eps = 1e-5;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_case_001)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_case_002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_case_003)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_case_004)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_case_005)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_case_006)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, error_case_001)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    double eps = 1e-5;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true});

    auto tensor_desc_y1 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, output_mask),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, error_case_002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    double eps = 1e-5;
    auto output_mask = BoolArrayDesc(vector<bool>{false, false});

    auto tensor_desc_y1 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, output_mask),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, error_case_003)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    double eps = 1e-5;

    auto tensor_desc_y1 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, nullptr, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, error_case_004)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    double eps = 1e-5;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true});

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, output_mask),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, error_case_005)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    double eps = 1e-5;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true});

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_beta, eps, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, dtype_relation_x2_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, dtype_relation_beta_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, tensor_desc_beta, 1e-5, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, dtype_relation_xout_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, inactive_output_null_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto output_mask = BoolArrayDesc(vector<bool>{false, true});
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormDynamicQuantV2,
        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, 1e-5, output_mask),
        OUTPUT((aclTensor*)nullptr, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend910b_inactive_output_null_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto output_mask = BoolArrayDesc(vector<bool>{false, true});
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormDynamicQuantV2,
        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, 1e-5, output_mask),
        OUTPUT((aclTensor*)nullptr, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_rank_zero_x_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_INNER_TILING_ERROR);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_rank_zero_active_int32_output_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({2, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({2, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({2, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5, nullptr),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_INNER_TILING_ERROR);
}

namespace {
struct EmptyV2Shapes {
    array<vector<int64_t>, 6> inputs;
    array<vector<int64_t>, 5> outputs;
    aclDataType quantType = ACL_INT8;
};

EmptyV2Shapes MakeEmptyV2Shapes(const vector<int64_t>& xShape, aclDataType quantType = ACL_INT8)
{
    vector<int64_t> gammaShape = {xShape.back()};
    vector<int64_t> scaleShape(xShape.begin(), xShape.end() - 1);
    auto yShape = xShape;
    if (quantType == ACL_INT32) {
        yShape.back() /= 8;
    }
    return {{xShape, xShape, gammaShape, gammaShape, gammaShape, gammaShape},
            {yShape, yShape, xShape, scaleShape, scaleShape},
            quantType};
}

aclnnStatus CheckEmptyV2Shapes(const EmptyV2Shapes& shapes, uint64_t& workspaceSize)
{
    auto x1 = TensorDesc(shapes.inputs[0], ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(shapes.inputs[1], ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc(shapes.inputs[2], ACL_FLOAT16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc(shapes.inputs[3], ACL_FLOAT16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc(shapes.inputs[4], ACL_FLOAT16, ACL_FORMAT_ND);
    auto beta = TensorDesc(shapes.inputs[5], ACL_FLOAT16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(shapes.outputs[0], shapes.quantType, ACL_FORMAT_ND);
    auto y2 = TensorDesc(shapes.outputs[1], shapes.quantType, ACL_FORMAT_ND);
    auto xOut = TensorDesc(shapes.outputs[2], ACL_FLOAT16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc(shapes.outputs[3], ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc(shapes.outputs[4], ACL_FLOAT, ACL_FORMAT_ND);
    auto mask = BoolArrayDesc(vector<bool>{true, true});
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuantV2, INPUT(x1, x2, gamma, smooth1, smooth2, beta, 1e-5, mask),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_empty_active_y2_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto shapes = MakeEmptyV2Shapes({2, 64});
    shapes.outputs[1] = {0, 64};
    uint64_t workspaceSize = 0;
    EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_empty_input_shapes_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (size_t index = 1; index < 6; ++index) {
        SCOPED_TRACE(index);
        auto shapes = MakeEmptyV2Shapes({0, 64});
        shapes.inputs[index] = index == 1 ? vector<int64_t>{0, 32} : vector<int64_t>{32};
        uint64_t workspaceSize = 0;
        EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
    for (size_t index : {2U, 5U}) {
        SCOPED_TRACE(index);
        for (const auto& invalidShape : vector<vector<int64_t>>{{}, {1, 64}}) {
            SCOPED_TRACE(testing::PrintToString(invalidShape));
            auto shapes = MakeEmptyV2Shapes({0, 64});
            shapes.inputs[index] = invalidShape;
            uint64_t workspaceSize = 0;
            EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_ERR_PARAM_INVALID);
        }
    }
    auto shapes = MakeEmptyV2Shapes({2, 64});
    shapes.inputs[1] = {0, 64};
    uint64_t workspaceSize = 0;
    EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_empty_output_shapes_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (size_t index = 0; index < 5; ++index) {
        SCOPED_TRACE(index);
        auto shapes = MakeEmptyV2Shapes({0, 64});
        shapes.outputs[index] = index < 3 ? vector<int64_t>{1, 64} : vector<int64_t>{1};
        uint64_t workspaceSize = 0;
        EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
    for (size_t index = 0; index < 3; ++index) {
        SCOPED_TRACE(index);
        auto shapes = MakeEmptyV2Shapes({0, 64});
        shapes.outputs[index] = {0, 32};
        uint64_t workspaceSize = 0;
        EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_empty_packed_shapes_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (size_t index : {0U, 1U}) {
        SCOPED_TRACE(index);
        for (const auto& invalidShape : vector<vector<int64_t>>{{0, 7}, {1, 8}, {1, 0, 8}}) {
            SCOPED_TRACE(testing::PrintToString(invalidShape));
            auto shapes = MakeEmptyV2Shapes({0, 64}, ACL_INT32);
            shapes.outputs[index] = invalidShape;
            uint64_t workspaceSize = 0;
            EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_ERR_PARAM_INVALID);
        }
    }
    uint64_t workspaceSize = 0;
    EXPECT_EQ(CheckEmptyV2Shapes(MakeEmptyV2Shapes({0, 63}, ACL_INT4), workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_all_outputs_empty_no_workspace)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (aclDataType dtype : {ACL_INT8, ACL_INT4, ACL_INT32}) {
        SCOPED_TRACE(dtype);
        for (const auto& shape : vector<vector<int64_t>>{{0, 64}, {0, 0}, {2, 0, 64}}) {
            SCOPED_TRACE(testing::PrintToString(shape));
            uint64_t workspaceSize = 123;
            EXPECT_EQ(CheckEmptyV2Shapes(MakeEmptyV2Shapes(shape, dtype), workspaceSize), ACLNN_SUCCESS);
            EXPECT_EQ(workspaceSize, 0U);
        }
    }
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_empty_reduce_scale_layouts)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (const auto& scaleShape : vector<vector<int64_t>>{{2, 3}, {6}, {2, 3, 1}}) {
        SCOPED_TRACE(testing::PrintToString(scaleShape));
        auto shapes = MakeEmptyV2Shapes({2, 3, 0});
        shapes.outputs[3] = scaleShape;
        shapes.outputs[4] = scaleShape;
        uint64_t workspaceSize = 0;
        EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend950_empty_single_output_masks)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (bool processFirst : {false, true}) {
        SCOPED_TRACE(processFirst);
        for (const auto& shape : vector<vector<int64_t>>{{0, 64}, {0, 0}, {2, 0}}) {
            SCOPED_TRACE(testing::PrintToString(shape));
            auto x = TensorDesc(shape, ACL_FLOAT16, ACL_FORMAT_ND);
            auto gamma = TensorDesc({shape.back()}, ACL_FLOAT16, ACL_FORMAT_ND);
            auto y1 = TensorDesc(processFirst ? shape : vector<int64_t>{1}, ACL_INT8, ACL_FORMAT_ND);
            auto y2 = TensorDesc(processFirst ? vector<int64_t>{1} : shape, ACL_INT8, ACL_FORMAT_ND);
            auto scale1 = TensorDesc({processFirst ? shape[0] : 1}, ACL_FLOAT, ACL_FORMAT_ND);
            auto scale2 = TensorDesc({processFirst ? 1 : shape[0]}, ACL_FLOAT, ACL_FORMAT_ND);
            auto mask = BoolArrayDesc(vector<bool>{processFirst, !processFirst});
            auto ut = OP_API_UT(
                aclnnAddRmsNormDynamicQuantV2,
                INPUT(x, x, gamma, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5, mask),
                OUTPUT(y1, y2, x, scale1, scale2));
            uint64_t workspaceSize = 123;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
            if (shape[0] == 0) {
                EXPECT_EQ(workspaceSize, 0U);
            }
        }
    }
}

TEST_F(l2_add_rms_norm_dynamic_quant_v2_test, ascend910b_empty_shortcut_unchanged)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto shapes = MakeEmptyV2Shapes({2, 64});
    shapes.outputs[1] = {0, 64};
    uint64_t workspaceSize = 123;
    EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    shapes = MakeEmptyV2Shapes({0, 64});
    shapes.inputs[2] = {1, 64};
    shapes.outputs[0] = {1, 64};
    EXPECT_EQ(CheckEmptyV2Shapes(shapes, workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

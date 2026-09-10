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

#include "../../../../op_host/op_api/aclnn_rms_norm_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_rms_norm_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "rms_norm_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "rms_norm_quant_test TearDown" << endl; }
};

static aclnnStatus TestAscend950GetWorkspaceSizeWithShapes(
    const vector<int64_t>& xShape, const vector<int64_t>& gammaShape, const vector<int64_t>& betaShape,
    const vector<int64_t>& scaleShape, const vector<int64_t>& offsetShape, const vector<int64_t>& yShape)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorDesc(xShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc(gammaShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto beta = TensorDesc(betaShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scale = TensorDesc(scaleShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto offset = TensorDesc(offsetShape, ACL_INT8, ACL_FORMAT_ND);
    auto y = TensorDesc(yShape, ACL_INT8, ACL_FORMAT_ND);
    constexpr double epsilon = 1e-6;

    auto ut = OP_API_UT(aclnnRmsNormQuant, INPUT(x, gamma, beta, scale, offset, epsilon, y), OUTPUT());
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST_F(l2_rms_norm_quant_test, case_fp16_001)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_s = TensorDesc(
        {
            1,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_o = TensorDesc(
        {
            1,
        },
        ACL_INT8, ACL_FORMAT_ND);

    auto tensor_desc_y = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    double eps = 1e-6;

    auto ut = OP_API_UT(
        aclnnRmsNormQuant,
        INPUT(tensor_desc_x1, tensor_desc_gamma, tensor_desc_beta, tensor_desc_s, tensor_desc_o, eps, tensor_desc_y),
        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_quant_test, case_bf16_002)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_beta = TensorDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);

    auto tensor_desc_s = TensorDesc(
        {
            1,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_o = TensorDesc(
        {
            1,
        },
        ACL_INT8, ACL_FORMAT_ND);

    auto tensor_desc_y = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    double eps = 1e-6;

    auto ut = OP_API_UT(
        aclnnRmsNormQuant,
        INPUT(tensor_desc_x1, tensor_desc_gamma, tensor_desc_beta, tensor_desc_s, tensor_desc_o, eps, tensor_desc_y),
        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_quant_test, case_ascend950_empty_x_003)
{
    EXPECT_EQ(TestAscend950GetWorkspaceSizeWithShapes({0, 64}, {1, 64}, {1, 64}, {1}, {1}, {0, 64}),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_quant_test, case_ascend950_empty_gamma_004)
{
    EXPECT_EQ(TestAscend950GetWorkspaceSizeWithShapes({8, 64}, {0}, {1, 64}, {1}, {1}, {8, 64}),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_quant_test, case_ascend950_empty_beta_005)
{
    EXPECT_EQ(TestAscend950GetWorkspaceSizeWithShapes({8, 64}, {1, 64}, {0}, {1}, {1}, {8, 64}),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_quant_test, case_ascend950_empty_scale_006)
{
    EXPECT_EQ(TestAscend950GetWorkspaceSizeWithShapes({8, 64}, {1, 64}, {1, 64}, {0}, {1}, {8, 64}),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_quant_test, case_ascend950_empty_offset_007)
{
    EXPECT_EQ(TestAscend950GetWorkspaceSizeWithShapes({8, 64}, {1, 64}, {1, 64}, {1}, {0}, {8, 64}),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_quant_test, case_ascend950_empty_y_008)
{
    EXPECT_EQ(TestAscend950GetWorkspaceSizeWithShapes({8, 64}, {1, 64}, {1, 64}, {1}, {1}, {0, 64}),
              ACLNN_ERR_PARAM_INVALID);
}

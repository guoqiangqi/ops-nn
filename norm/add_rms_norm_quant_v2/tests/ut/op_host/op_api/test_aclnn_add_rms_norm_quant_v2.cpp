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

#include "../../../../op_host/op_api/aclnn_add_rms_norm_quant_v2.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_add_rms_norm_quant_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_quant_v2_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_quant_v2_test TearDown" << endl; }
};

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950PR_9589_case_dyn_001)
{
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

    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, tensor_desc_beta, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, (aclTensor*)nullptr));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950PR_9589_case_stc_001)
{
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

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);

    auto tensor_desc_z2 = TensorDesc(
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

    bool divMode = true;
    double eps = 1e-5;
    int64_t axis = -1L;

    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2,
                              tensor_desc_z1, tensor_desc_z2, tensor_desc_beta, axis, eps, divMode),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, (aclTensor*)nullptr));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 以下三条覆盖 950 的 dtype 组合校验（CheckDtypeCombinationV2）。
// 上面两条老用例没有设 SocVersion，走不到 IsSocVersion950() 分支，这个校验此前一条 UT 都没有。
// 合法/非法的判定以 op_host/config/ascend950/add_rms_norm_quant_v2_binary.json 为准。

// (float16, scales=float16, zeroPoints=float16, y=int8) 在 json 里有已编译 binary，必须放行
TEST_F(l2_add_rms_norm_quant_v2_test, ascend950PR_dtype_tuple_fp16_accepted)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto z1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto rmsNormOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormQuantV2,
        INPUT(x1, x2, gamma, s1, (aclTensor*)nullptr, z1, (aclTensor*)nullptr, (aclTensor*)nullptr, -1L, 1e-5, true),
        OUTPUT(y1, y2, xOut, rmsNormOut));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// (bfloat16, scales=bfloat16, zeroPoints=float32) 不在 json 的元组表里，必须拒
TEST_F(l2_add_rms_norm_quant_v2_test, ascend950PR_dtype_tuple_bf16_scales_fp32_zp_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto s1 = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto z1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto rmsNormOut = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormQuantV2,
        INPUT(x1, x2, gamma, s1, (aclTensor*)nullptr, z1, (aclTensor*)nullptr, (aclTensor*)nullptr, -1L, 1e-5, true),
        OUTPUT(y1, y2, xOut, rmsNormOut));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// zeroPoints1 与 zeroPoints2 必须同型：单看每个元组都合法，但两者不一致，仍要拒
TEST_F(l2_add_rms_norm_quant_v2_test, ascend950PR_zero_points_mismatch_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto s1 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto s2 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto z1 = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    auto z2 = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto rmsNormOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(x1, x2, gamma, s1, s2, z1, z2, (aclTensor*)nullptr, -1L, 1e-5, true),
                        OUTPUT(y1, y2, xOut, rmsNormOut));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

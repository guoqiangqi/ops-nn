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

#include "norm/rms_norm_grad_quant/op_api/aclnn_rms_norm_grad_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_rms_norm_grad_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "rms_norm_grad_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "rms_norm_grad_quant_test TearDown" << endl; }
};

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_quant_hifloat8_001)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_bf16_quant_hifloat8_002)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_quant_int8_003)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_quant_int8_div_mode_false_004)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = false;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== Additional dtype combinations ====================

TEST_F(l2_rms_norm_grad_quant_test, case_bf16_quant_int8_005)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp32_quant_hifloat8_006)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp32_quant_int8_007)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_gamma_fp16_scales_fp16_hifloat8_008)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_bf16_gamma_bf16_scales_bf16_int8_div_false_009)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = false;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_fp16_scales_fp16_int8_010)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_bf16_gamma_bf16_hifloat8_011)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== Optional parameter: offsetXOptional=nullptr ====================

TEST_F(l2_rms_norm_grad_quant_test, case_offset_nullptr_012)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              nullptr, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== Higher dimension shapes ====================

TEST_F(l2_rms_norm_grad_quant_test, case_3d_shape_013)
{
    auto tensor_desc_dy = TensorDesc({2, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({2, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({2, 4, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_rms_norm_grad_quant_test, case_4d_shape_014)
{
    auto tensor_desc_dy = TensorDesc({2, 2, 4, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({2, 2, 4, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({2, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({2, 2, 4, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== Empty tensor (gamma dim=0) ====================

TEST_F(l2_rms_norm_grad_quant_test, case_empty_gamma_015)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND950);
    auto tensor_desc_dy = TensorDesc({8, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 0}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0U);
}

namespace {
struct EmptyApiCase {
    std::string name;
    std::vector<std::vector<int64_t>> shapes = {{2, 0}, {2, 0}, {2}, {0}, {1}, {1}, {2, 0}, {0}};
    std::vector<aclDataType> dtypes = {ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT, ACL_FLOAT16,
                                       ACL_FLOAT,   ACL_INT32,   ACL_INT8,  ACL_FLOAT};
    const char* quantMode = "static";
    bool withOffset = true;
    bool divMode = true;
    bool zeroWorkspace = true;
    aclnnStatus expected = ACLNN_ERR_PARAM_INVALID;
    op::SocVersion soc = op::SocVersion::ASCEND950;
};

EmptyApiCase MakeEmptyApiCase(const char* name, bool emptyBatch = false)
{
    EmptyApiCase result;
    result.name = name;
    if (emptyBatch) {
        result.shapes = {{0, 64}, {0, 64}, {0}, {64}, {1}, {1}, {0, 64}, {64}};
        result.zeroWorkspace = false;
    }
    return result;
}

std::vector<EmptyApiCase> EmptyApiCases()
{
    std::vector<EmptyApiCase> cases;
    const auto addShape = [&](const char* name, size_t index, std::vector<int64_t> shape, bool batch = false) {
        auto item = MakeEmptyApiCase(name, batch);
        item.shapes[index] = shape;
        cases.push_back(item);
    };
    addShape("x_shape", 1, {3, 0});
    addShape("dx_shape", 6, {2, 1});
    addShape("dgamma_nonempty", 7, {1});
    addShape("rstd_prefix", 2, {3});
    addShape("rank_relation", 2, {2, 1});
    addShape("empty_scale", 4, {0});
    addShape("scalar_scale", 4, {});
    addShape("empty_offset", 5, {0});
    addShape("scalar_offset", 5, {});
    addShape("dy_rank_one", 0, {0});
    addShape("dy_rank_nine", 0, {2, 1, 1, 1, 1, 1, 1, 1, 0});
    addShape("scalar_rstd", 2, {});
    addShape("rstd_rank_eight", 2, {2, 1, 1, 1, 1, 1, 1, 1});
    addShape("scalar_gamma", 3, {});
    addShape("gamma_rank_eight", 3, {1, 1, 1, 1, 1, 1, 1, 0});
    addShape("negative_dy", 0, {-1, 0});
    addShape("negative_rstd", 2, {-1});
    addShape("negative_gamma", 3, {-1, 0});
    addShape("empty_batch_gamma_suffix", 3, {32}, true);
    addShape("empty_batch_rstd_prefix", 2, {1}, true);
    addShape("empty_batch_dx_shape", 6, {0, 32}, true);
    addShape("empty_batch_dgamma_shape", 7, {32}, true);

    const std::array<aclDataType, 8> invalidDtypes = {ACL_INT32, ACL_FLOAT, ACL_FLOAT16, ACL_BF16,
                                                      ACL_BF16,  ACL_FLOAT, ACL_FLOAT,   ACL_FLOAT16};
    const std::array<const char*, 8> dtypeNames = {"dy_dtype",    "x_dtype",      "rstd_dtype", "gamma_dtype",
                                                   "scale_dtype", "offset_dtype", "dx_dtype",   "dgamma_dtype"};
    for (size_t i = 0; i < invalidDtypes.size(); ++i) {
        auto item = MakeEmptyApiCase(dtypeNames[i]);
        item.dtypes[i] = invalidDtypes[i];
        cases.push_back(item);
    }
    auto item = MakeEmptyApiCase("quant_mode");
    item.quantMode = "dynamic";
    cases.push_back(item);
    item = MakeEmptyApiCase("nonempty_dy_empty_gamma");
    item.shapes[0] = item.shapes[1] = item.shapes[6] = {2, 64};
    cases.push_back(item);

    item = MakeEmptyApiCase("null_optional_and_default_mode");
    item.quantMode = nullptr;
    item.withOffset = false;
    item.divMode = false;
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("empty_batch_default_mode", true);
    item.quantMode = nullptr;
    item.withOffset = false;
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("empty_batch_bf16_hifloat8", true);
    item.dtypes = {ACL_BF16, ACL_BF16, ACL_FLOAT, ACL_FLOAT, ACL_BF16, ACL_INT32, ACL_HIFLOAT8, ACL_FLOAT};
    item.divMode = false;
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("empty_batch_float", true);
    item.dtypes[0] = item.dtypes[1] = item.dtypes[3] = ACL_FLOAT;
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("empty_both");
    item.shapes = {{0, 0}, {0, 0}, {0}, {0}, {1}, {1}, {0, 0}, {0}};
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("multiaxis_empty_gamma");
    item.shapes = {{2, 3, 4, 0}, {2, 3, 4, 0}, {2, 3}, {4, 0}, {1}, {1}, {2, 3, 4, 0}, {4, 0}};
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("multiaxis_empty_batch", true);
    item.shapes = {{2, 0, 4, 8}, {2, 0, 4, 8}, {2, 0}, {4, 8}, {1}, {1}, {2, 0, 4, 8}, {4, 8}};
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("maximum_rstd_rank");
    item.shapes[0] = item.shapes[1] = item.shapes[6] = {2, 1, 1, 1, 1, 1, 1, 0};
    item.shapes[2] = {2, 1, 1, 1, 1, 1, 1};
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    item = MakeEmptyApiCase("maximum_gamma_rank");
    item.shapes[0] = item.shapes[1] = item.shapes[6] = {2, 1, 1, 1, 1, 1, 1, 0};
    item.shapes[3] = item.shapes[7] = {1, 1, 1, 1, 1, 1, 0};
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);

    // The shared ACLNN entry must retain its pre-existing non-regbase early return.
    item = MakeEmptyApiCase("non_regbase_preserves_early_return");
    item.soc = op::SocVersion::ASCEND910B;
    item.shapes[0] = item.shapes[1] = item.shapes[6] = {2, 64};
    item.dtypes[6] = ACL_FLOAT;
    item.quantMode = "dynamic";
    item.expected = ACLNN_SUCCESS;
    cases.push_back(item);
    return cases;
}
} // namespace

class RmsNormGradQuantEmptyApiTest : public testing::TestWithParam<EmptyApiCase> {};

TEST_P(RmsNormGradQuantEmptyApiTest, ValidatesMetadataBeforeEmptyReturn)
{
    const auto& param = GetParam();
    op::SocVersionManager platform(param.soc);
    std::vector<TensorDesc> tensors;
    for (size_t i = 0; i < param.shapes.size(); ++i) {
        tensors.emplace_back(param.shapes[i], param.dtypes[i], ACL_FORMAT_ND);
    }
    uint64_t workspaceSize = 1;
    const auto run = [&](const auto& offset) {
        auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                            INPUT(tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], offset, param.quantMode,
                                  param.divMode, tensors[6], tensors[7]),
                            OUTPUT());
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };
    EXPECT_EQ(param.withOffset ? run(tensors[5]) : run(nullptr), param.expected);
    if (param.expected == ACLNN_SUCCESS && param.zeroWorkspace) {
        EXPECT_EQ(workspaceSize, 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(EmptyTensorValidation, RmsNormGradQuantEmptyApiTest, testing::ValuesIn(EmptyApiCases()),
                         [](const testing::TestParamInfo<EmptyApiCase>& info) { return info.param.name; });

// ==================== Null pointer negative cases ====================

TEST_F(l2_rms_norm_grad_quant_test, case_nullptr_dy_016)
{
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(nullptr, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rms_norm_grad_quant_test, case_nullptr_x_017)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, nullptr, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rms_norm_grad_quant_test, case_nullptr_rstd_018)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, nullptr, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rms_norm_grad_quant_test, case_nullptr_gamma_019)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, nullptr, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rms_norm_grad_quant_test, case_nullptr_scales_x_020)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, nullptr,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rms_norm_grad_quant_test, case_nullptr_dx_out_021)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dgamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, nullptr, tensor_desc_dgamma),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_rms_norm_grad_quant_test, case_nullptr_dgamma_out_022)
{
    auto tensor_desc_dy = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_rstd = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scales_x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_offset_x = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    auto tensor_desc_dx = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    char quantMode[] = "static";
    bool divMode = true;

    auto ut = OP_API_UT(aclnnRmsNormGradQuant,
                        INPUT(tensor_desc_dy, tensor_desc_x, tensor_desc_rstd, tensor_desc_gamma, tensor_desc_scales_x,
                              tensor_desc_offset_x, quantMode, divMode, tensor_desc_dx, nullptr),
                        OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

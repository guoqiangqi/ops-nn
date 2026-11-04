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

#include "../../../../op_host/op_api/aclnn_add_rms_norm_dynamic_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include "opdev/platform.h"

using namespace std;

class l2_add_rms_norm_dynamic_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_dynamic_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_dynamic_quant_test TearDown" << endl; }
};

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910B_case_001)
{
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
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910B_case_002)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

//***************************************************************************************************************
TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_001)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_002)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_003)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_004)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_rank_zero_x_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormDynamicQuant,
        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5),
        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_INNER_TILING_ERROR);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_rank_one_x_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormDynamicQuant,
        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5),
        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_INNER_TILING_ERROR);
}

namespace {
using EmptyOutputShapes = array<vector<int64_t>, 5>;

EmptyOutputShapes MakeEmptyOutputShapes(const vector<int64_t>& xShape)
{
    vector<int64_t> scaleShape(xShape.begin(), xShape.end() - 1);
    return {xShape, xShape, xShape, scaleShape, scaleShape};
}

aclnnStatus CheckEmptyShapes(const vector<int64_t>& xShape, const EmptyOutputShapes& outputShapes,
                             uint64_t& workspaceSize)
{
    auto x = TensorDesc(xShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({xShape.back()}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(outputShapes[0], ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(outputShapes[1], ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(outputShapes[2], ACL_FLOAT16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc(outputShapes[3], ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc(outputShapes[4], ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x, x, gamma, gamma, gamma, 1e-5),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_empty_active_y2_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto outputs = MakeEmptyOutputShapes({2, 64});
    outputs[1] = {0, 64};
    uint64_t workspaceSize = 0;
    EXPECT_EQ(CheckEmptyShapes({2, 64}, outputs, workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_empty_output_shapes_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (size_t index = 0; index < 5; ++index) {
        SCOPED_TRACE(index);
        auto outputs = MakeEmptyOutputShapes({0, 64});
        outputs[index] = index < 3 ? vector<int64_t>{1, 64} : vector<int64_t>{1};
        uint64_t workspaceSize = 0;
        EXPECT_EQ(CheckEmptyShapes({0, 64}, outputs, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
    // A zero element count alone does not make the output shape valid.
    for (size_t index = 0; index < 3; ++index) {
        SCOPED_TRACE(index);
        auto outputs = MakeEmptyOutputShapes({0, 64});
        outputs[index] = {0, 32};
        uint64_t workspaceSize = 0;
        EXPECT_EQ(CheckEmptyShapes({0, 64}, outputs, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_all_outputs_empty_no_workspace)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (const auto& shape : vector<vector<int64_t>>{{0, 64}, {0, 0}, {2, 0, 64}}) {
        SCOPED_TRACE(testing::PrintToString(shape));
        uint64_t workspaceSize = 123;
        EXPECT_EQ(CheckEmptyShapes(shape, MakeEmptyOutputShapes(shape), workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_empty_reduce_scale_layouts)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (const auto& scaleShape : vector<vector<int64_t>>{{2, 3}, {6}, {2, 3, 1}}) {
        SCOPED_TRACE(testing::PrintToString(scaleShape));
        auto outputs = MakeEmptyOutputShapes({2, 3, 0});
        outputs[3] = scaleShape;
        outputs[4] = scaleShape;
        uint64_t workspaceSize = 0;
        EXPECT_EQ(CheckEmptyShapes({2, 3, 0}, outputs, workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_empty_batch_flattened_outputs)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    EmptyOutputShapes outputs = {{{0, 64}, {0, 64}, {2, 0, 64}, {0}, {0}}};
    uint64_t workspaceSize = 123;
    EXPECT_EQ(CheckEmptyShapes({2, 0, 64}, outputs, workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_empty_single_output)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y1 = TensorDesc({0, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x, x, gamma, (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5),
                        OUTPUT(y1, y2, x, scale1, scale2));
    uint64_t workspaceSize = 123;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910b_empty_shortcut_unchanged)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto outputs = MakeEmptyOutputShapes({2, 64});
    outputs[1] = {0, 64};
    uint64_t workspaceSize = 123;
    EXPECT_EQ(CheckEmptyShapes({2, 64}, outputs, workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    outputs = MakeEmptyOutputShapes({0, 64});
    outputs[0] = {1, 64};
    EXPECT_EQ(CheckEmptyShapes({0, 64}, outputs, workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

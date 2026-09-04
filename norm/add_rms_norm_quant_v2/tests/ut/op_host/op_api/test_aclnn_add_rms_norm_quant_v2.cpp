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

static aclnnStatus RunGammaShapeCase(op::SocVersion socVersion, const vector<int64_t>& xShape,
                                     const vector<int64_t>& gammaShape, const vector<int64_t>& quantParamShape)
{
    op::SocVersionManager versionManager(socVersion);
    auto x1 = TensorDesc(xShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(xShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc(gammaShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto beta = TensorDesc(gammaShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scales1 = TensorDesc(quantParamShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto zeroPoints1 = TensorDesc(quantParamShape, ACL_INT32, ACL_FORMAT_ND);
    auto y1 = TensorDesc(xShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(xShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(xShape, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormQuantV2,
        INPUT(x1, x2, gamma, scales1, (aclTensor*)nullptr, zeroPoints1, (aclTensor*)nullptr, beta, -1L, 1e-5, true),
        OUTPUT(y1, y2, xOut, (aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

struct Ascend950V2Case {
    explicit Ascend950V2Case(aclDataType x = ACL_FLOAT16) : xDtype(x), betaDtype(x), xOutDtype(x), resOutDtype(x) {}

    aclDataType xDtype;
    aclDataType scales1Dtype{ACL_FLOAT};
    aclDataType scales2Dtype{ACL_FLOAT};
    aclDataType zeroPoints1Dtype{ACL_INT32};
    aclDataType zeroPoints2Dtype{ACL_INT32};
    aclDataType betaDtype;
    aclDataType y1Dtype{ACL_INT8};
    aclDataType y2Dtype{ACL_INT8};
    aclDataType xOutDtype;
    aclDataType resOutDtype;
    bool hasScales2{false};
    bool hasZeroPoints1{false};
    bool hasZeroPoints2{false};
    bool hasBeta{false};
    bool hasXOut{true};
    bool hasResOut{false};
};

static aclnnStatus RunAscend950V2Case(const Ascend950V2Case& testCase)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1 = TensorDesc({8, 64}, testCase.xDtype, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, testCase.xDtype, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, testCase.xDtype, ACL_FORMAT_ND);
    auto scales1 = TensorDesc({64}, testCase.scales1Dtype, ACL_FORMAT_ND);
    auto scales2 = TensorDesc({64}, testCase.scales2Dtype, ACL_FORMAT_ND);
    auto zeroPoints1 = TensorDesc({64}, testCase.zeroPoints1Dtype, ACL_FORMAT_ND);
    auto zeroPoints2 = TensorDesc({64}, testCase.zeroPoints2Dtype, ACL_FORMAT_ND);
    auto beta = TensorDesc({64}, testCase.betaDtype, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, testCase.y1Dtype, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, testCase.y2Dtype, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, testCase.xOutDtype, ACL_FORMAT_ND);
    auto resOut = TensorDesc({8, 64}, testCase.resOutDtype, ACL_FORMAT_ND);

    aclTensor* scales2Ptr = testCase.hasScales2 ? scales2.ToAclTypeRawPtr() : nullptr;
    aclTensor* zeroPoints1Ptr = testCase.hasZeroPoints1 ? zeroPoints1.ToAclTypeRawPtr() : nullptr;
    aclTensor* zeroPoints2Ptr = testCase.hasZeroPoints2 ? zeroPoints2.ToAclTypeRawPtr() : nullptr;
    aclTensor* betaPtr = testCase.hasBeta ? beta.ToAclTypeRawPtr() : nullptr;
    aclTensor* xOutPtr = testCase.hasXOut ? xOut.ToAclTypeRawPtr() : nullptr;
    aclTensor* resOutPtr = testCase.hasResOut ? resOut.ToAclTypeRawPtr() : nullptr;

    auto ut = OP_API_UT(
        aclnnAddRmsNormQuantV2,
        INPUT(x1, x2, gamma, scales1, scales2Ptr, zeroPoints1Ptr, zeroPoints2Ptr, betaPtr, -1L, 1e-5, true),
        OUTPUT(y1, y2, xOutPtr, resOutPtr));

    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

static aclnnStatus RunLegacyResOnlyCase(op::SocVersion socVersion)
{
    op::SocVersionManager versionManager(socVersion);
    auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scales1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto zeroPoints1 = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto resOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(x1, x2, gamma, scales1, (aclTensor*)nullptr, zeroPoints1, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, -1L, 1e-5, true),
                        OUTPUT(y1, y2, (aclTensor*)nullptr, resOut));

    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_910b_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND910B, {8, 64}, {1, 64}, {1}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_910_93_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND910_93, {8, 64}, {1, 64}, {1}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_310p_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND310P, {8, 64}, {1, 64}, {1}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_ascend950_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, {8, 64}, {1, 64}, {64}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_matching_x_is_not_squeezed_on_ascend950)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, {8, 64}, {8, 64}, {8, 64}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_not_matching_x_is_rejected_on_ascend950)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, {8, 64}, {2, 64}, {2, 64}), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_multi_axis_gamma_suffix_through_rank7)
{
    const vector<int64_t> xShape = {2, 1, 2, 2, 2, 2, 2, 8};
    for (size_t gammaRank = 1; gammaRank < xShape.size(); ++gammaRank) {
        SCOPED_TRACE("gammaRank=" + to_string(gammaRank));
        const vector<int64_t> gammaShape(xShape.end() - gammaRank, xShape.end());
        EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, xShape, gammaShape, gammaShape), ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_gamma_rank_greater_than_x)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, {8, 64}, {1, 8, 64}, {1, 8, 64}), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_requires_x_out)
{
    Ascend950V2Case testCase;
    testCase.hasXOut = false;
    testCase.hasResOut = true;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_x_only)
{
    EXPECT_EQ(RunAscend950V2Case(Ascend950V2Case()), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_x_and_res)
{
    Ascend950V2Case testCase;
    testCase.hasResOut = true;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, legacy_res_only_output_remains_supported)
{
    EXPECT_EQ(RunLegacyResOnlyCase(op::SocVersion::ASCEND910B), ACLNN_SUCCESS);
    EXPECT_EQ(RunLegacyResOnlyCase(op::SocVersion::ASCEND910_93), ACLNN_SUCCESS);
    EXPECT_EQ(RunLegacyResOnlyCase(op::SocVersion::ASCEND310P), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_binary_dtype_tuple)
{
    Ascend950V2Case testCase;
    testCase.scales1Dtype = ACL_FLOAT16;
    testCase.zeroPoints1Dtype = ACL_FLOAT16;
    testCase.hasZeroPoints1 = true;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_all_binary_dtype_tuples)
{
    struct QuantDtypeTuple {
        aclDataType x;
        aclDataType scales;
        aclDataType zeroPoints;
        bool hasZeroPoints;
    };
    const array<QuantDtypeTuple, 12> validTuples = {{
        {ACL_FLOAT16, ACL_FLOAT16, ACL_INT32, false},
        {ACL_FLOAT16, ACL_FLOAT, ACL_INT32, false},
        {ACL_BF16, ACL_BF16, ACL_INT32, false},
        {ACL_BF16, ACL_FLOAT, ACL_INT32, false},
        {ACL_FLOAT, ACL_FLOAT, ACL_INT32, false},
        {ACL_FLOAT16, ACL_FLOAT, ACL_INT32, true},
        {ACL_BF16, ACL_FLOAT, ACL_INT32, true},
        {ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, true},
        {ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, true},
        {ACL_BF16, ACL_BF16, ACL_BF16, true},
        {ACL_FLOAT16, ACL_FLOAT, ACL_FLOAT, true},
        {ACL_BF16, ACL_FLOAT, ACL_FLOAT, true},
    }};

    for (size_t index = 0; index < validTuples.size(); ++index) {
        SCOPED_TRACE("validTupleIndex=" + to_string(index));
        const auto& tuple = validTuples[index];
        Ascend950V2Case testCase(tuple.x);
        testCase.scales1Dtype = tuple.scales;
        testCase.zeroPoints1Dtype = tuple.zeroPoints;
        testCase.hasZeroPoints1 = tuple.hasZeroPoints;
        EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_invalid_binary_dtype_tuples)
{
    struct QuantDtypeTuple {
        aclDataType x;
        aclDataType scales;
        aclDataType zeroPoints;
        bool hasZeroPoints;
    };
    const array<QuantDtypeTuple, 5> invalidTuples = {{
        {ACL_FLOAT, ACL_FLOAT16, ACL_INT32, false},
        {ACL_FLOAT16, ACL_BF16, ACL_INT32, false},
        {ACL_BF16, ACL_BF16, ACL_FLOAT, true},
        {ACL_FLOAT, ACL_FLOAT, ACL_INT32, true},
        {ACL_FLOAT16, ACL_FLOAT16, ACL_INT32, true},
    }};

    for (size_t index = 0; index < invalidTuples.size(); ++index) {
        SCOPED_TRACE("invalidTupleIndex=" + to_string(index));
        const auto& tuple = invalidTuples[index];
        Ascend950V2Case testCase(tuple.x);
        testCase.scales1Dtype = tuple.scales;
        testCase.zeroPoints1Dtype = tuple.zeroPoints;
        testCase.hasZeroPoints1 = tuple.hasZeroPoints;
        EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_zero_points2_without_scales2)
{
    Ascend950V2Case testCase;
    testCase.hasZeroPoints2 = true;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_unsupported_binary_dtype_tuple)
{
    Ascend950V2Case testCase(ACL_BF16);
    testCase.scales1Dtype = ACL_BF16;
    testCase.zeroPoints1Dtype = ACL_FLOAT;
    testCase.hasZeroPoints1 = true;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_beta_dtype_mismatch)
{
    Ascend950V2Case testCase;
    testCase.hasBeta = true;
    testCase.betaDtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_y_dtype_mismatch)
{
    Ascend950V2Case testCase;
    testCase.y2Dtype = ACL_HIFLOAT8;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_scales_dtype_mismatch)
{
    Ascend950V2Case testCase;
    testCase.hasScales2 = true;
    testCase.scales2Dtype = ACL_FLOAT16;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_zero_points_dtype_mismatch)
{
    Ascend950V2Case testCase;
    testCase.hasZeroPoints1 = true;
    testCase.hasZeroPoints2 = true;
    testCase.zeroPoints2Dtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_x_out_dtype_mismatch)
{
    Ascend950V2Case testCase;
    testCase.xOutDtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_res_out_dtype_mismatch)
{
    Ascend950V2Case testCase;
    testCase.hasResOut = true;
    testCase.resOutDtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950V2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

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

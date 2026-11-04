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
#include <utility>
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

static aclnnStatus RunGammaShapeCase(op::SocVersion socVersion, const vector<int64_t>& gammaShape,
                                     const vector<int64_t>& quantParamShape)
{
    op::SocVersionManager versionManager(socVersion);
    auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc(gammaShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto beta = TensorDesc(gammaShape, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scales1 = TensorDesc(quantParamShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto zeroPoints1 = TensorDesc(quantParamShape, ACL_INT32, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormQuantV2,
        INPUT(x1, x2, gamma, scales1, (aclTensor*)nullptr, zeroPoints1, (aclTensor*)nullptr, beta, -1L, 1e-5, true),
        OUTPUT(y1, y2, xOut, (aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

struct Ascend950DtypeCase {
    aclDataType x2Dtype{ACL_FLOAT16};
    aclDataType gammaDtype{ACL_FLOAT16};
    aclDataType scales1Dtype{ACL_FLOAT};
    aclDataType scales2Dtype{ACL_FLOAT};
    aclDataType zeroPoints1Dtype{ACL_INT32};
    aclDataType zeroPoints2Dtype{ACL_INT32};
    aclDataType betaDtype{ACL_FLOAT16};
    aclDataType y1Dtype{ACL_INT8};
    aclDataType y2Dtype{ACL_INT8};
    aclDataType xOutDtype{ACL_FLOAT16};
    aclDataType resOutDtype{ACL_FLOAT16};
};

static aclnnStatus RunAscend950DtypeCase(const Ascend950DtypeCase& testCase)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, testCase.x2Dtype, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, testCase.gammaDtype, ACL_FORMAT_ND);
    auto scales1 = TensorDesc({64}, testCase.scales1Dtype, ACL_FORMAT_ND);
    auto scales2 = TensorDesc({64}, testCase.scales2Dtype, ACL_FORMAT_ND);
    auto zeroPoints1 = TensorDesc({64}, testCase.zeroPoints1Dtype, ACL_FORMAT_ND);
    auto zeroPoints2 = TensorDesc({64}, testCase.zeroPoints2Dtype, ACL_FORMAT_ND);
    auto beta = TensorDesc({64}, testCase.betaDtype, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, testCase.y1Dtype, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, testCase.y2Dtype, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, testCase.xOutDtype, ACL_FORMAT_ND);
    auto resOut = TensorDesc({8, 64}, testCase.resOutDtype, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(x1, x2, gamma, scales1, scales2, zeroPoints1, zeroPoints2, beta, -1L, 1e-5, true),
                        OUTPUT(y1, y2, xOut, resOut));

    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

static aclnnStatus RunOutputContractCase(op::SocVersion socVersion, bool hasXOut, bool hasResOut, bool hasBeta,
                                         bool divMode = true)
{
    op::SocVersionManager versionManager(socVersion);
    const vector<int64_t> quantShape = socVersion == op::SocVersion::ASCEND950 ? vector<int64_t>{64} :
                                                                                 vector<int64_t>{1};
    auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scales1 = TensorDesc(quantShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto zeroPoints1 = TensorDesc(quantShape, ACL_INT32, ACL_FORMAT_ND);
    auto beta = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto resOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    aclTensor* betaPtr = hasBeta ? beta.ToAclTypeRawPtr() : nullptr;
    aclTensor* xOutPtr = hasXOut ? xOut.ToAclTypeRawPtr() : nullptr;
    aclTensor* resOutPtr = hasResOut ? resOut.ToAclTypeRawPtr() : nullptr;
    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(x1, x2, gamma, scales1, (aclTensor*)nullptr, zeroPoints1, (aclTensor*)nullptr, betaPtr,
                              -1L, 1e-5, divMode),
                        OUTPUT(y1, y2, xOutPtr, resOutPtr));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

// Quant parameters are channel-wise so legacy products use the existing V1 fallback.
static aclnnStatus RunQuantParamDtypeCase(op::SocVersion socVersion, aclDataType xDtype, aclDataType scales1Dtype,
                                          aclDataType zeroPoints1Dtype, aclDataType scales2Dtype = ACL_DT_UNDEFINED,
                                          aclDataType zeroPoints2Dtype = ACL_DT_UNDEFINED, bool perTensor = false)
{
    op::SocVersionManager versionManager(socVersion);
    const vector<int64_t> quantShape = perTensor ? vector<int64_t>{1} : vector<int64_t>{64};
    auto x1 = TensorDesc({8, 64}, xDtype, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, xDtype, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, xDtype, ACL_FORMAT_ND);
    auto beta = TensorDesc({64}, xDtype, ACL_FORMAT_ND);
    auto scales1 = TensorDesc(quantShape, scales1Dtype, ACL_FORMAT_ND);
    auto scales2 = TensorDesc(quantShape, scales2Dtype == ACL_DT_UNDEFINED ? ACL_FLOAT : scales2Dtype, ACL_FORMAT_ND);
    auto zeroPoints1 = TensorDesc(quantShape, zeroPoints1Dtype == ACL_DT_UNDEFINED ? ACL_INT32 : zeroPoints1Dtype,
                                  ACL_FORMAT_ND);
    auto zeroPoints2 = TensorDesc(quantShape, zeroPoints2Dtype == ACL_DT_UNDEFINED ? ACL_INT32 : zeroPoints2Dtype,
                                  ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, xDtype, ACL_FORMAT_ND);
    aclTensor* scales2Ptr = scales2Dtype == ACL_DT_UNDEFINED ? nullptr : scales2.ToAclTypeRawPtr();
    aclTensor* zeroPoints1Ptr = zeroPoints1Dtype == ACL_DT_UNDEFINED ? nullptr : zeroPoints1.ToAclTypeRawPtr();
    aclTensor* zeroPoints2Ptr = zeroPoints2Dtype == ACL_DT_UNDEFINED ? nullptr : zeroPoints2.ToAclTypeRawPtr();
    auto ut = OP_API_UT(
        aclnnAddRmsNormQuantV2,
        INPUT(x1, x2, gamma, scales1, scales2Ptr, zeroPoints1Ptr, zeroPoints2Ptr, beta, -1L, 1e-5, true),
        OUTPUT(y1, y2, xOut, (aclTensor*)nullptr));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_casts_legacy_first_quant_params)
{
    for (auto xDtype : {ACL_FLOAT16, ACL_BF16}) {
        for (auto scalesDtype : {ACL_FLOAT16, ACL_FLOAT}) {
            for (auto zeroPointsDtype : {ACL_INT8, ACL_INT32}) {
                SCOPED_TRACE(testing::Message()
                             << "x=" << xDtype << " scale=" << scalesDtype << " zp=" << zeroPointsDtype);
                EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, scalesDtype, zeroPointsDtype),
                          ACLNN_SUCCESS);
            }
        }
        EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, ACL_FLOAT16, ACL_FLOAT), ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_promotes_fp16_scale_without_first_zero_point)
{
    for (auto xDtype : {ACL_FLOAT16, ACL_BF16}) {
        EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, ACL_FLOAT16, ACL_DT_UNDEFINED),
                  ACLNN_SUCCESS);
        EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, ACL_FLOAT16, ACL_DT_UNDEFINED, ACL_FLOAT),
                  ACLNN_SUCCESS);
        EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, ACL_FLOAT16, ACL_DT_UNDEFINED,
                                         ACL_DT_UNDEFINED, ACL_INT32),
                  ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_compatibility_uses_converted_dual_param_types)
{
    for (auto xDtype : {ACL_FLOAT16, ACL_BF16}) {
        for (auto scalesDtype : {ACL_FLOAT16, ACL_FLOAT}) {
            for (auto zeroPointsDtype : {ACL_INT8, ACL_INT32}) {
                SCOPED_TRACE(testing::Message()
                             << "x=" << xDtype << " scale=" << scalesDtype << " zp=" << zeroPointsDtype);
                EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, scalesDtype, zeroPointsDtype,
                                                 ACL_FLOAT, ACL_INT32),
                          ACLNN_SUCCESS);
            }
        }
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_preserves_native_quant_param_combinations)
{
    for (auto xDtype : {ACL_FLOAT16, ACL_BF16, ACL_FLOAT}) {
        EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, xDtype, xDtype, xDtype, xDtype),
                  ACLNN_SUCCESS);
        EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, xDtype, ACL_DT_UNDEFINED), ACLNN_SUCCESS);
    }
    for (auto xDtype : {ACL_FLOAT16, ACL_BF16}) {
        for (auto zeroPointsDtype : {ACL_INT32, ACL_FLOAT}) {
            EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, xDtype, ACL_FLOAT, zeroPointsDtype, ACL_FLOAT,
                                             zeroPointsDtype),
                      ACLNN_SUCCESS);
        }
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_compatibility_rejects_unsupported_effective_types)
{
    for (auto zeroPointsDtype : {ACL_UINT8, ACL_INT16, ACL_INT64}) {
        EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, ACL_FLOAT16, ACL_FLOAT, zeroPointsDtype),
                  ACLNN_ERR_PARAM_INVALID);
    }
    EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, ACL_FLOAT16, ACL_FLOAT, ACL_INT8, ACL_FLOAT, ACL_INT8),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(
        RunQuantParamDtypeCase(op::SocVersion::ASCEND950, ACL_FLOAT16, ACL_FLOAT16, ACL_INT8, ACL_FLOAT16, ACL_INT32),
        ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, ACL_BF16, ACL_BF16, ACL_INT8), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, ACL_FLOAT, ACL_FLOAT16, ACL_DT_UNDEFINED),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunQuantParamDtypeCase(op::SocVersion::ASCEND950, ACL_FLOAT, ACL_FLOAT, ACL_INT8),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, legacy_first_quant_param_conversions_remain_supported)
{
    for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93, op::SocVersion::ASCEND310P}) {
        for (auto scalesDtype : {ACL_FLOAT16, ACL_FLOAT}) {
            for (auto zeroPointsDtype : {ACL_INT8, ACL_INT32}) {
                SCOPED_TRACE(testing::Message() << "soc=" << static_cast<int>(soc) << " scale=" << scalesDtype
                                                << " zp=" << zeroPointsDtype);
                // Exercise both native V2 (per-tensor) and V1 fallback (per-channel).
                for (bool perTensor : {false, true}) {
                    EXPECT_EQ(RunQuantParamDtypeCase(soc, ACL_FLOAT16, scalesDtype, zeroPointsDtype, ACL_DT_UNDEFINED,
                                                     ACL_DT_UNDEFINED, perTensor),
                              ACLNN_SUCCESS);
                    if (soc != op::SocVersion::ASCEND310P) {
                        EXPECT_EQ(RunQuantParamDtypeCase(soc, ACL_BF16, scalesDtype, zeroPointsDtype, ACL_DT_UNDEFINED,
                                                         ACL_DT_UNDEFINED, perTensor),
                                  ACLNN_SUCCESS);
                    }
                }
            }
        }
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_requires_x_out_with_optional_res_and_beta)
{
    for (bool hasResOut : {false, true}) {
        for (bool hasBeta : {false, true}) {
            for (bool divMode : {false, true}) {
                SCOPED_TRACE(testing::Message() << "res=" << hasResOut << " beta=" << hasBeta << " div=" << divMode);
                EXPECT_EQ(RunOutputContractCase(op::SocVersion::ASCEND950, false, hasResOut, hasBeta, divMode),
                          ACLNN_ERR_PARAM_NULLPTR);
            }
        }
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_x_out_with_optional_res_and_beta)
{
    for (bool hasResOut : {false, true}) {
        for (bool hasBeta : {false, true}) {
            for (bool divMode : {false, true}) {
                SCOPED_TRACE(testing::Message() << "res=" << hasResOut << " beta=" << hasBeta << " div=" << divMode);
                EXPECT_EQ(RunOutputContractCase(op::SocVersion::ASCEND950, true, hasResOut, hasBeta, divMode),
                          ACLNN_SUCCESS);
            }
        }
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, legacy_res_only_output_remains_supported)
{
    for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93, op::SocVersion::ASCEND310P}) {
        SCOPED_TRACE(testing::Message() << "soc=" << static_cast<int>(soc));
        EXPECT_EQ(RunOutputContractCase(soc, false, true, false), ACLNN_SUCCESS);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, legacy_output_contract_rejects_invalid_combinations)
{
    for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93, op::SocVersion::ASCEND310P}) {
        SCOPED_TRACE(testing::Message() << "soc=" << static_cast<int>(soc));
        EXPECT_EQ(RunOutputContractCase(soc, false, false, false), ACLNN_ERR_PARAM_NULLPTR);
        EXPECT_EQ(RunOutputContractCase(soc, true, true, false), ACLNN_ERR_PARAM_NULLPTR);
        EXPECT_EQ(RunOutputContractCase(soc, false, true, true), ACLNN_ERR_PARAM_NULLPTR);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_910b_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND910B, {1, 64}, {1}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_910_93_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND910_93, {1, 64}, {1}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_310p_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND310P, {1, 64}, {1}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_leading_one_keeps_ascend950_compatibility)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, {1, 64}, {64}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_matching_x_is_not_squeezed_on_ascend950)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, {8, 64}, {8, 64}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, gamma_2d_not_matching_x_is_rejected_on_ascend950)
{
    EXPECT_EQ(RunGammaShapeCase(op::SocVersion::ASCEND950, {2, 64}, {2, 64}), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_accepts_v1_aligned_dtype_relations)
{
    EXPECT_EQ(RunAscend950DtypeCase(Ascend950DtypeCase()), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_x2_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.x2Dtype = ACL_BF16;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_gamma_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.gammaDtype = ACL_BF16;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_beta_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.betaDtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_scales_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.scales2Dtype = ACL_FLOAT16;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_zero_points_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.zeroPoints2Dtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_y_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.y2Dtype = ACL_HIFLOAT8;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_x_out_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.xOutDtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_res_out_dtype_mismatch)
{
    Ascend950DtypeCase testCase;
    testCase.resOutDtype = ACL_FLOAT;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_rejects_unsupported_dtype_combination)
{
    Ascend950DtypeCase testCase;
    testCase.scales1Dtype = ACL_BF16;
    testCase.scales2Dtype = ACL_BF16;
    EXPECT_EQ(RunAscend950DtypeCase(testCase), ACLNN_ERR_PARAM_INVALID);
}

// Ascend 950 supports zeroPoints2 without scales2; the second-path scale defaults to 1.
TEST_F(l2_add_rms_norm_quant_v2_test, ascend950_zero_points2_only_no_scales2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scales1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto zeroPoints2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(x1, x2, gamma, scales1, (aclTensor*)nullptr, (aclTensor*)nullptr, zeroPoints2,
                              (aclTensor*)nullptr, -1L, 1e-5, true),
                        OUTPUT(y1, y2, xOut, (aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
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

namespace {
struct EmptyQuantV2Case {
    vector<int64_t> x{0, 16};
    vector<int64_t> x2{0, 16};
    vector<int64_t> gamma{16};
    vector<int64_t> beta{16};
    vector<int64_t> scale{16};
    vector<int64_t> quantParam{16};
    vector<int64_t> y1{0, 16};
    vector<int64_t> y2{0, 16};
    vector<int64_t> sum{0, 16};
    vector<int64_t> res{0, 16};
    aclDataType xType{ACL_FLOAT16};
    aclDataType x2Type{ACL_FLOAT16};
    aclDataType scaleType{ACL_FLOAT};
    aclDataType zeroType{ACL_INT32};
    aclDataType scale2Type{ACL_FLOAT};
    aclDataType zero2Type{ACL_INT32};
    aclDataType yType{ACL_INT8};
    bool hasScale2{true};
    bool hasZero1{true};
    bool hasZero2{true};
    bool hasBeta{true};
    bool hasRes{true};
    bool hasXOut{true};
};

aclnnStatus RunEmptyQuantV2Case(const EmptyQuantV2Case& testCase, uint64_t& workspaceSize)
{
    auto x1 = TensorDesc(testCase.x, testCase.xType, ACL_FORMAT_ND);
    auto x2 = TensorDesc(testCase.x2, testCase.x2Type, ACL_FORMAT_ND);
    auto gamma = TensorDesc(testCase.gamma, testCase.xType, ACL_FORMAT_ND);
    auto beta = TensorDesc(testCase.beta, testCase.xType, ACL_FORMAT_ND);
    auto scale = TensorDesc(testCase.scale, testCase.scaleType, ACL_FORMAT_ND);
    auto zero = TensorDesc(testCase.quantParam, testCase.zeroType, ACL_FORMAT_ND);
    auto optionalScale = TensorDesc(testCase.quantParam, testCase.scale2Type, ACL_FORMAT_ND);
    auto optionalZero = TensorDesc(testCase.quantParam, testCase.zero2Type, ACL_FORMAT_ND);
    auto y1 = TensorDesc(testCase.y1, testCase.yType, ACL_FORMAT_ND);
    auto y2 = TensorDesc(testCase.y2, testCase.yType, ACL_FORMAT_ND);
    auto sum = TensorDesc(testCase.sum, testCase.xType, ACL_FORMAT_ND);
    auto res = TensorDesc(testCase.res, testCase.xType, ACL_FORMAT_ND);
    auto* scale2 = testCase.hasScale2 ? optionalScale.ToAclTypeRawPtr() : nullptr;
    auto* zero1 = testCase.hasZero1 ? zero.ToAclTypeRawPtr() : nullptr;
    auto* zero2 = testCase.hasZero2 ? optionalZero.ToAclTypeRawPtr() : nullptr;
    auto* betaPtr = testCase.hasBeta ? beta.ToAclTypeRawPtr() : nullptr;
    auto* resPtr = testCase.hasRes ? res.ToAclTypeRawPtr() : nullptr;
    auto* sumPtr = testCase.hasXOut ? sum.ToAclTypeRawPtr() : nullptr;
    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(x1, x2, gamma, scale, scale2, zero1, zero2, betaPtr, -1L, 1e-6, true),
                        OUTPUT(y1, y2, sumPtr, resPtr));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST_F(l2_add_rms_norm_quant_v2_test, regbase_empty_valid_shapes)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const vector<pair<vector<int64_t>, vector<int64_t>>> shapes = {
        {{0, 16}, {16}}, {{2, 0}, {0}}, {{0, 0}, {0}}, {{2, 0, 16}, {16}}, {{2, 0, 16}, {0, 16}}, {{0}, {0}}};
    for (const auto& shape : shapes) {
        for (auto dtype : {ACL_FLOAT16, ACL_BF16, ACL_FLOAT}) {
            SCOPED_TRACE(::testing::Message() << ::testing::PrintToString(shape.first) << " dtype=" << dtype);
            EmptyQuantV2Case testCase;
            testCase.x = testCase.x2 = testCase.y1 = testCase.y2 = testCase.sum = testCase.res = shape.first;
            testCase.gamma = testCase.beta = testCase.scale = testCase.quantParam = shape.second;
            testCase.xType = testCase.x2Type = dtype;
            testCase.zeroType = testCase.zero2Type = dtype == ACL_FLOAT ? ACL_FLOAT : ACL_INT32;
            uint64_t workspaceSize = 1;
            EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_SUCCESS);
            EXPECT_EQ(workspaceSize, 0U);
        }
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, regbase_empty_preserves_dtype_compatibility_without_cast_tasks)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (auto dtype : {ACL_FLOAT16, ACL_BF16}) {
        EmptyQuantV2Case testCase;
        testCase.xType = testCase.x2Type = dtype;
        testCase.gamma = testCase.beta = {1, 16};
        testCase.scaleType = ACL_FLOAT16;
        testCase.zeroType = ACL_INT8;
        testCase.hasScale2 = testCase.hasZero2 = false;
        uint64_t workspaceSize = 1;
        EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
        // zeroPoints2 INT8 has no compatibility cast and must still be rejected.
        testCase.hasScale2 = testCase.hasZero2 = true;
        testCase.zero2Type = ACL_INT8;
        EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, regbase_empty_rejects_invalid_descriptors)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (int i = 0; i < 12; ++i) {
        SCOPED_TRACE(i);
        EmptyQuantV2Case testCase;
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
                testCase.beta = {8};
                break;
            case 4:
                testCase.y1 = {1, 16};
                break;
            case 5:
                testCase.y2 = {1, 16};
                break;
            case 6:
                testCase.sum = {1, 16};
                break;
            case 7:
                testCase.res = {1, 16};
                break;
            case 8:
                testCase.gamma = {};
                break;
            case 9:
                testCase.yType = ACL_FLOAT;
                break;
            case 10:
                testCase.x2Type = ACL_BF16;
                break;
            case 11:
                testCase.gamma = {1, 1, 16};
                break;
        }
        uint64_t workspaceSize = 0;
        EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, regbase_nonempty_input_empty_y2_is_not_empty_execution)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    EmptyQuantV2Case testCase;
    testCase.x = testCase.x2 = testCase.y1 = testCase.sum = testCase.res = {2, 16};
    uint64_t workspaceSize = 0;
    EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_quant_v2_test, legacy_empty_short_circuit_is_unchanged)
{
    for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93, op::SocVersion::ASCEND310P}) {
        op::SocVersionManager versionManager(soc);
        EmptyQuantV2Case testCase;
        testCase.y2 = {1, 16};
        uint64_t workspaceSize = 1;
        // Keep the pre-existing legacy short circuit; RegBase validation must not leak into it.
        EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

TEST_F(l2_add_rms_norm_quant_v2_test, regbase_empty_optional_descriptors)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (int enabled = 0; enabled < 4; ++enabled) {
        SCOPED_TRACE(enabled);
        EmptyQuantV2Case testCase;
        testCase.hasScale2 = enabled == 1;
        testCase.hasZero1 = enabled == 2;
        testCase.hasZero2 = enabled == 3;
        testCase.hasBeta = testCase.hasRes = false;
        uint64_t workspaceSize = 1;
        EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
        if (enabled != 0) {
            for (const auto& badShape :
                 {vector<int64_t>{0}, vector<int64_t>{8}, vector<int64_t>{},
                  vector<int64_t>{1, 1, 1, 1, 1, 1, 1, 1, 16}, vector<int64_t>{0, 2147483648LL}}) {
                testCase.quantParam = badShape;
                EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
            }
            // An empty optional input must also be validated when x1 is nonempty.
            testCase.quantParam = {0};
            testCase.x = testCase.x2 = testCase.y1 = testCase.y2 = testCase.sum = {2, 16};
            EXPECT_EQ(RunEmptyQuantV2Case(testCase, workspaceSize), ACLNN_ERR_PARAM_INVALID);
        }
    }
    EmptyQuantV2Case rankAlias;
    rankAlias.scale = rankAlias.quantParam = {1, 16};
    uint64_t aliasWorkspaceSize = 1;
    EXPECT_EQ(RunEmptyQuantV2Case(rankAlias, aliasWorkspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(aliasWorkspaceSize, 0U);
    EmptyQuantV2Case missingOutput;
    missingOutput.hasXOut = false;
    uint64_t workspaceSize = 0;
    EXPECT_EQ(RunEmptyQuantV2Case(missingOutput, workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_add_rms_norm_quant_v2_test, regbase_empty_large_dimensions_dtype_compatibility)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t maxDim = 2147483647;
    const vector<int64_t> emptyShape{0, maxDim, maxDim, maxDim};
    const vector<int64_t> strides{1, 1, 1, 1};
    const vector<int64_t> storageShape{0};
    for (auto dtype : {ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(dtype);
        // Explicit strides and empty storage avoid constructing contiguous strides for these zero-element inputs.
        auto x1 = TensorDesc(emptyShape, dtype, ACL_FORMAT_ND, strides, 0, storageShape);
        auto x2 = TensorDesc(emptyShape, dtype, ACL_FORMAT_ND, strides, 0, storageShape);
        auto gamma = TensorDesc(emptyShape, dtype, ACL_FORMAT_ND, strides, 0, storageShape);
        auto scales1 = TensorDesc(emptyShape, ACL_FLOAT16, ACL_FORMAT_ND, strides, 0, storageShape);
        auto zeroPoints1 = TensorDesc(emptyShape, ACL_INT8, ACL_FORMAT_ND, strides, 0, storageShape);
        auto y1 = TensorDesc(emptyShape, ACL_INT8, ACL_FORMAT_ND, strides, 0, storageShape);
        auto y2 = TensorDesc(emptyShape, ACL_INT8, ACL_FORMAT_ND, strides, 0, storageShape);
        auto xOut = TensorDesc(emptyShape, dtype, ACL_FORMAT_ND, strides, 0, storageShape);
        auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                            INPUT(x1, x2, gamma, scales1, (aclTensor*)nullptr, zeroPoints1, (aclTensor*)nullptr,
                                  (aclTensor*)nullptr, -1L, 1e-6, true),
                            OUTPUT(y1, y2, xOut, (aclTensor*)nullptr));
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
/*
 * Empty-Tensor delta cases for aclnnAddRmsNormQuantV2 (AddRmsNormQuantV2).
 * Case set source: run/design/Validation.md §2.2 (UT-V2-01..UT-V2-12).
 * Positive rows assert the already-supported consistent-empty early exit
 * (ACL_SUCCESS + workspaceSize == 0). Negative rows assert the TARGET
 * semantics of the empty-Tensor increment (reject empty x illegal dtype/rank
 * and empty x mismatched combinations); before the implementation change
 * these expectations are intentionally red on the old implementation, whose
 * early exit precedes CheckParamsV2.
 */
#include <vector>

#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_add_rms_norm_quant_v2.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_add_rms_norm_quant_v2_empty_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_quant_v2_empty_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_quant_v2_empty_test TearDown" << endl; }
};

struct EmptyV2Case {
    op::SocVersion soc{op::SocVersion::ASCEND950};
    vector<int64_t> xShape{0, 64};
    vector<int64_t> gammaShape{64};
    vector<int64_t> quantShape{64};
    const vector<int64_t>* scales2{nullptr};
    const vector<int64_t>* zp1{nullptr};
    const vector<int64_t>* zp2{nullptr};
    const vector<int64_t>* beta{nullptr};
    vector<int64_t> y1Shape{0, 64};
    vector<int64_t> y2Shape{0, 64};
    vector<int64_t> xOutShape{0, 64};
    const vector<int64_t>* resOut{nullptr};
    aclDataType yDtype{ACL_INT8};
    aclDataType xDtype{ACL_FLOAT16};
    aclDataType scaleDtype{ACL_FLOAT};
    aclDataType zpDtype{ACL_INT32};
};

// Helper mirrors the existing RunOutputContractCase / RunAscend950DtypeCase patterns
// (parameterised shapes/dtypes, GetWorkspaceSize only). Optional tensors absent from
// the case are passed as nullptr, matching the presence semantics the empty predicate
// and the non-regbase mode-combination check key off.
static aclnnStatus RunEmptyV2Case(const EmptyV2Case& testCase, uint64_t* workspaceSize = nullptr)
{
    op::SocVersionManager versionManager(testCase.soc);
    auto x1 = TensorDesc(testCase.xShape, testCase.xDtype, ACL_FORMAT_ND);
    auto x2 = TensorDesc(testCase.xShape, testCase.xDtype, ACL_FORMAT_ND);
    auto gamma = TensorDesc(testCase.gammaShape, testCase.xDtype, ACL_FORMAT_ND);
    auto scales1 = TensorDesc(testCase.quantShape, testCase.scaleDtype, ACL_FORMAT_ND);
    TensorDesc scales2Desc(vector<int64_t>{1}, testCase.scaleDtype, ACL_FORMAT_ND);
    TensorDesc zp1Desc(vector<int64_t>{1}, testCase.zpDtype, ACL_FORMAT_ND);
    TensorDesc zp2Desc(vector<int64_t>{1}, testCase.zpDtype, ACL_FORMAT_ND);
    TensorDesc betaDesc(vector<int64_t>{1}, testCase.xDtype, ACL_FORMAT_ND);
    aclTensor* s2Ptr = nullptr;
    aclTensor* z1Ptr = nullptr;
    aclTensor* z2Ptr = nullptr;
    aclTensor* betaPtr = nullptr;
    if (testCase.scales2 != nullptr) {
        scales2Desc = TensorDesc(*testCase.scales2, testCase.scaleDtype, ACL_FORMAT_ND);
        s2Ptr = scales2Desc.ToAclTypeRawPtr();
    }
    if (testCase.zp1 != nullptr) {
        zp1Desc = TensorDesc(*testCase.zp1, testCase.zpDtype, ACL_FORMAT_ND);
        z1Ptr = zp1Desc.ToAclTypeRawPtr();
    }
    if (testCase.zp2 != nullptr) {
        zp2Desc = TensorDesc(*testCase.zp2, testCase.zpDtype, ACL_FORMAT_ND);
        z2Ptr = zp2Desc.ToAclTypeRawPtr();
    }
    if (testCase.beta != nullptr) {
        betaDesc = TensorDesc(*testCase.beta, testCase.xDtype, ACL_FORMAT_ND);
        betaPtr = betaDesc.ToAclTypeRawPtr();
    }
    auto y1 = TensorDesc(testCase.y1Shape, testCase.yDtype, ACL_FORMAT_ND);
    auto y2 = TensorDesc(testCase.y2Shape, testCase.yDtype, ACL_FORMAT_ND);
    auto xOut = TensorDesc(testCase.xOutShape, testCase.xDtype, ACL_FORMAT_ND);
    TensorDesc resOutDesc(vector<int64_t>{1}, testCase.xDtype, ACL_FORMAT_ND);
    aclTensor* resOutPtr = nullptr;
    if (testCase.resOut != nullptr) {
        resOutDesc = TensorDesc(*testCase.resOut, testCase.xDtype, ACL_FORMAT_ND);
        resOutPtr = resOutDesc.ToAclTypeRawPtr();
    }

    auto ut = OP_API_UT(aclnnAddRmsNormQuantV2,
                        INPUT(x1, x2, gamma, scales1, s2Ptr, z1Ptr, z2Ptr, betaPtr, -1L, 1e-5, true),
                        OUTPUT(y1, y2, xOut, resOutPtr));

    uint64_t workspaceSizeLocal = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSizeLocal);
    if (workspaceSize != nullptr) {
        *workspaceSize = workspaceSizeLocal;
    }
    return ret;
}

// UT-V2-01: consistent empty with beta + resOut combo (fp16 x, fp32 scale, int32 zp -> int8).
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_consistent_beta_res_0x64)
{
    EmptyV2Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.beta = &testCase.gammaShape;
    testCase.resOut = &testCase.xShape;
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunEmptyV2Case(testCase, &workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// UT-V2-02: consistent empty, tail dim 0, resOut requested, hifloat8 outputs, no zero points.
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_consistent_tail_res_4x0)
{
    EmptyV2Case testCase;
    testCase.xShape = {4, 0};
    testCase.gammaShape = {0};
    testCase.quantShape = {0};
    testCase.yDtype = ACL_HIFLOAT8;
    testCase.xDtype = ACL_BF16;
    testCase.y1Shape = {4, 0};
    testCase.y2Shape = {4, 0};
    testCase.xOutShape = {4, 0};
    const vector<int64_t> resShape{4, 0};
    testCase.resOut = &resShape;
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunEmptyV2Case(testCase, &workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// UT-V2-03: consistent empty with zp2-only (second scale defaults to 1 on 950), e4m3fn outputs, resOut absent.
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_consistent_zp2only_0x64)
{
    EmptyV2Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp2 = &testCase.quantShape;
    testCase.yDtype = ACL_FLOAT8_E4M3FN;
    testCase.xDtype = ACL_FLOAT;
    testCase.scaleDtype = ACL_FLOAT;
    testCase.zpDtype = ACL_FLOAT;
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunEmptyV2Case(testCase, &workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// UT-V2-04: empty x illegal x dtype int8 must be rejected (target semantics; red before the change —
// the old early exit precedes CheckParamsV2 dtype validation).
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_x_dtype_int8)
{
    EmptyV2Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.beta = &testCase.gammaShape;
    testCase.resOut = &testCase.xShape;
    testCase.xDtype = ACL_INT8;
    EXPECT_EQ(RunEmptyV2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V2-05: empty x rank 9 must be rejected (max supported rank is 8; red before the change).
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_rank9)
{
    EmptyV2Case testCase;
    testCase.xShape = {0, 1, 1, 1, 1, 1, 1, 1, 1};
    testCase.gammaShape = {1, 1, 1, 1, 1, 1, 1, 1};
    testCase.quantShape = {1, 1, 1, 1, 1, 1, 1, 1};
    testCase.y1Shape = {0, 1, 1, 1, 1, 1, 1, 1, 1};
    testCase.y2Shape = {0, 1, 1, 1, 1, 1, 1, 1, 1};
    testCase.xOutShape = {0, 1, 1, 1, 1, 1, 1, 1, 1};
    EXPECT_EQ(RunEmptyV2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V2-06: gamma empty + x1 non-empty must be rejected.
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_gamma_empty_x1_nonempty)
{
    EmptyV2Case testCase;
    testCase.xShape = {4, 64};
    testCase.gammaShape = {0};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.y1Shape = {4, 64};
    testCase.y2Shape = {4, 64};
    testCase.xOutShape = {4, 64};
    EXPECT_EQ(RunEmptyV2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V2-07: y2Out empty + x1 non-empty must be rejected.
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_y2_empty_x1_nonempty)
{
    EmptyV2Case testCase;
    testCase.xShape = {4, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.y1Shape = {4, 64};
    testCase.y2Shape = {0, 64};
    testCase.xOutShape = {4, 64};
    EXPECT_EQ(RunEmptyV2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V2-08: x1 empty + resOut shape mismatch must be rejected (resOut coupling).
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_res_mismatch)
{
    EmptyV2Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    const vector<int64_t> resShape{2, 64};
    testCase.resOut = &resShape;
    EXPECT_EQ(RunEmptyV2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V2-09: x1 empty + beta (5,) mismatched with gamma (64,) must be rejected (beta coupling).
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_beta_mismatch)
{
    EmptyV2Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    const vector<int64_t> betaShape{5};
    testCase.beta = &betaShape;
    testCase.resOut = &testCase.xShape;
    EXPECT_EQ(RunEmptyV2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V2-10: x1 empty + present-empty scales2 (0,) vs scales1 (64,) must be rejected.
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_s2_present_empty_mismatch)
{
    EmptyV2Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    const vector<int64_t> s2Shape{0};
    testCase.scales2 = &s2Shape;
    EXPECT_EQ(RunEmptyV2Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V2-11: non-regbase (910B) beta+xOut+resOut mode combination with empty x1 must stay rejected
// (target semantics; red before the change — the old early exit precedes the mode-combination check).
TEST_F(l2_add_rms_norm_quant_v2_empty_test, empty_reject_910b_mode_combination)
{
    EmptyV2Case testCase;
    testCase.soc = op::SocVersion::ASCEND910B;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.beta = &testCase.gammaShape;
    testCase.y1Shape = {0, 64};
    testCase.y2Shape = {0, 64};
    testCase.xOutShape = {0, 64};
    testCase.resOut = &testCase.xShape;
    EXPECT_NE(RunEmptyV2Case(testCase), ACLNN_SUCCESS);
}

// UT-V2-12: non-empty isomorphic baseline — tightening must not affect the non-empty path.
TEST_F(l2_add_rms_norm_quant_v2_empty_test, nonempty_isomorphic_baseline)
{
    EmptyV2Case testCase;
    testCase.xShape = {4, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.beta = &testCase.gammaShape;
    testCase.y1Shape = {4, 64};
    testCase.y2Shape = {4, 64};
    testCase.xOutShape = {4, 64};
    testCase.resOut = &testCase.xShape;
    EXPECT_EQ(RunEmptyV2Case(testCase), ACL_SUCCESS);
}

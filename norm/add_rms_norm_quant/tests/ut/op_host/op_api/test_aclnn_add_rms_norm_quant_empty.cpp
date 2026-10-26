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
 * Empty-Tensor delta cases for aclnnAddRmsNormQuant (AddRmsNormQuant V1).
 * Case set source: run/design/Validation.md §2.1 (UT-V1-01..UT-V1-10).
 * Positive rows assert the already-supported consistent-empty early exit
 * (ACL_SUCCESS + workspaceSize == 0). Negative rows assert the TARGET
 * semantics of the empty-Tensor increment (reject with ACLNN_ERR_PARAM_INVALID
 * for empty x mismatched/illegal combinations); before the implementation
 * change these expectations are intentionally red on the old implementation,
 * which early-exits successfully on x1/gamma/y2Out IsEmpty() alone.
 */
#include <vector>

#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_add_rms_norm_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_add_rms_norm_quant_empty_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_quant_empty_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_quant_empty_test TearDown" << endl; }
};

struct EmptyV1Case {
    vector<int64_t> xShape{0, 64};
    vector<int64_t> gammaShape{64};
    vector<int64_t> quantShape{64};
    const vector<int64_t>* scales2{nullptr};
    const vector<int64_t>* zp1{nullptr};
    const vector<int64_t>* zp2{nullptr};
    vector<int64_t> y1Shape{0, 64};
    vector<int64_t> y2Shape{0, 64};
    vector<int64_t> xOutShape{0, 64};
    aclDataType yDtype{ACL_INT8};
    aclDataType xDtype{ACL_FLOAT16};
    aclDataType scaleDtype{ACL_FLOAT};
    aclDataType zpDtype{ACL_INT32};
};

// Helper mirrors the existing RunGammaShapeCase pattern (parameterised shapes/dtypes,
// GetWorkspaceSize only). Absent optional tensors are passed as nullptr, matching the
// optional-input semantics the consistent-empty predicate keys off.
static aclnnStatus RunEmptyV1Case(const EmptyV1Case& testCase, uint64_t* workspaceSize = nullptr)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1 = TensorDesc(testCase.xShape, testCase.xDtype, ACL_FORMAT_ND);
    auto x2 = TensorDesc(testCase.xShape, testCase.xDtype, ACL_FORMAT_ND);
    auto gamma = TensorDesc(testCase.gammaShape, testCase.xDtype, ACL_FORMAT_ND);
    auto scales1 = TensorDesc(testCase.quantShape, testCase.scaleDtype, ACL_FORMAT_ND);
    TensorDesc scales2Desc(vector<int64_t>{1}, testCase.scaleDtype, ACL_FORMAT_ND);
    TensorDesc zp1Desc(vector<int64_t>{1}, testCase.zpDtype, ACL_FORMAT_ND);
    TensorDesc zp2Desc(vector<int64_t>{1}, testCase.zpDtype, ACL_FORMAT_ND);
    aclTensor* s2Ptr = nullptr;
    aclTensor* z1Ptr = nullptr;
    aclTensor* z2Ptr = nullptr;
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
    auto y1 = TensorDesc(testCase.y1Shape, testCase.yDtype, ACL_FORMAT_ND);
    auto y2 = TensorDesc(testCase.y2Shape, testCase.yDtype, ACL_FORMAT_ND);
    auto xOut = TensorDesc(testCase.xOutShape, testCase.xDtype, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormQuant, INPUT(x1, x2, gamma, scales1, s2Ptr, z1Ptr, z2Ptr, -1L, 1e-5, true),
                        OUTPUT(y1, y2, xOut));

    uint64_t workspaceSizeLocal = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSizeLocal);
    if (workspaceSize != nullptr) {
        *workspaceSize = workspaceSizeLocal;
    }
    return ret;
}

// UT-V1-01: consistent empty, leading dim 0, dual quant params (fp16 x, fp32 scale, int32 zp -> int8).
TEST_F(l2_add_rms_norm_quant_empty_test, empty_consistent_leading_0x64)
{
    EmptyV1Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.scales2 = &testCase.quantShape;
    testCase.zp1 = &testCase.quantShape;
    testCase.zp2 = &testCase.quantShape;
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunEmptyV1Case(testCase, &workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// UT-V1-02: consistent empty, tail dim 0, all quant params present-empty (0,), hifloat8 outputs.
TEST_F(l2_add_rms_norm_quant_empty_test, empty_consistent_tail_4x0)
{
    EmptyV1Case testCase;
    testCase.xShape = {4, 0};
    testCase.gammaShape = {0};
    testCase.quantShape = {0};
    testCase.scales2 = &testCase.quantShape;
    testCase.zp1 = &testCase.quantShape;
    testCase.zp2 = &testCase.quantShape;
    testCase.yDtype = ACL_HIFLOAT8;
    testCase.xDtype = ACL_BF16;
    // consistent-empty: outputs must match x1 (4,0) (Validation.md V1-P2: (4,0)x3);
    // the default (0,64) would make the case inconsistent-empty and be rejected
    testCase.y1Shape = {4, 0};
    testCase.y2Shape = {4, 0};
    testCase.xOutShape = {4, 0};
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunEmptyV1Case(testCase, &workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// UT-V1-03: consistent empty with zp2-only (no scales2, second scale defaults to 1 on 950), e4m3fn outputs.
TEST_F(l2_add_rms_norm_quant_empty_test, empty_consistent_zp2only_0x64)
{
    EmptyV1Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp2 = &testCase.quantShape;
    testCase.yDtype = ACL_FLOAT8_E4M3FN;
    testCase.xDtype = ACL_FLOAT;
    testCase.scaleDtype = ACL_FLOAT;
    testCase.zpDtype = ACL_FLOAT;
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunEmptyV1Case(testCase, &workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// UT-V1-04: gamma empty + x1 non-empty must be rejected (target semantics; red before the change).
TEST_F(l2_add_rms_norm_quant_empty_test, empty_reject_gamma_empty_x1_nonempty)
{
    EmptyV1Case testCase;
    testCase.xShape = {4, 64};
    testCase.gammaShape = {0};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.y1Shape = {4, 64};
    testCase.y2Shape = {4, 64};
    testCase.xOutShape = {4, 64};
    EXPECT_EQ(RunEmptyV1Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V1-05: y2Out empty + x1 non-empty must be rejected.
TEST_F(l2_add_rms_norm_quant_empty_test, empty_reject_y2_empty_x1_nonempty)
{
    EmptyV1Case testCase;
    testCase.xShape = {4, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.y1Shape = {4, 64};
    testCase.y2Shape = {0, 64};
    testCase.xOutShape = {4, 64};
    EXPECT_EQ(RunEmptyV1Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V1-06: x1 empty + y1Out shape mismatch must be rejected.
TEST_F(l2_add_rms_norm_quant_empty_test, empty_reject_y1_mismatch)
{
    EmptyV1Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.zp1 = &testCase.quantShape;
    testCase.y1Shape = {2, 64};
    EXPECT_EQ(RunEmptyV1Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V1-07: tail-empty x1 + zeroPoints1 (5,) mismatch must be rejected.
TEST_F(l2_add_rms_norm_quant_empty_test, empty_reject_zp1_mismatch)
{
    EmptyV1Case testCase;
    testCase.xShape = {4, 0};
    testCase.gammaShape = {0};
    const vector<int64_t> zp1Shape{5};
    testCase.zp1 = &zp1Shape;
    testCase.y1Shape = {4, 0};
    testCase.y2Shape = {4, 0};
    testCase.xOutShape = {4, 0};
    EXPECT_EQ(RunEmptyV1Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V1-08: x1 empty + present-empty scales2 (0,) vs scales1 (64,) must be rejected.
TEST_F(l2_add_rms_norm_quant_empty_test, empty_reject_s2_present_empty_mismatch)
{
    EmptyV1Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    const vector<int64_t> s2Shape{0};
    testCase.scales2 = &s2Shape;
    EXPECT_EQ(RunEmptyV1Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V1-09: empty x illegal y dtype must stay rejected (V1 already validates dtype before the early exit).
TEST_F(l2_add_rms_norm_quant_empty_test, empty_reject_illegal_y_dtype)
{
    EmptyV1Case testCase;
    testCase.xShape = {0, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.scales2 = &testCase.quantShape;
    testCase.zp1 = &testCase.quantShape;
    testCase.zp2 = &testCase.quantShape;
    testCase.yDtype = ACL_FLOAT16;
    EXPECT_EQ(RunEmptyV1Case(testCase), ACLNN_ERR_PARAM_INVALID);
}

// UT-V1-10: non-empty isomorphic baseline — tightening must not affect the non-empty path.
TEST_F(l2_add_rms_norm_quant_empty_test, nonempty_isomorphic_baseline)
{
    EmptyV1Case testCase;
    testCase.xShape = {4, 64};
    testCase.gammaShape = {64};
    testCase.quantShape = {64};
    testCase.scales2 = &testCase.quantShape;
    testCase.zp1 = &testCase.quantShape;
    testCase.zp2 = &testCase.quantShape;
    testCase.y1Shape = {4, 64};
    testCase.y2Shape = {4, 64};
    testCase.xOutShape = {4, 64};
    EXPECT_EQ(RunEmptyV1Case(testCase), ACL_SUCCESS);
}

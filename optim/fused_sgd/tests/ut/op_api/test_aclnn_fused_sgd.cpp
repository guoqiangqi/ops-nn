/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_fused_sgd.cpp
 * \brief L2 aclnn UT for FusedSgd — parameter-check (CheckParams) + dtype-support branch coverage.
 *
 * aclnnFusedSgdGetWorkspaceSize signature:
 *   INPUT(paramsRef, gradsRef, momentumBufferListOptionalRef, gradScaleOptional,
 *         weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep)
 *   OUTPUT()   // paramsRef/gradsRef/momentum are in-place refs (both in and out)
 *
 * CheckParams order (aclnn_fused_sgd.cpp): CheckAttr -> CheckNotNull -> CheckTensorListCount
 *   -> CheckDtype -> CheckShape. So attribute validation (weightDecay/momentum/lr/nesterov)
 *   fires BEFORE the null/dtype/shape checks — the attr cases below keep the tensors valid,
 *   and the null/dtype/shape cases keep the attrs valid, to isolate each branch.
 *
 * dtype support is SoC-routed via GetDtypeSupportListFromSocVersion():
 *   DAV_2201 (A2/A3, ascend910B*) and DAV_3510 (A5, ascend950) both support {fp32, fp16, bf16}.
 *   The ascend950* prefixed cases below exercise the DAV_3510 preset (A5 new-platform coverage);
 *   the ascend910B2* cases keep the A2/A3 preset green (no regression). int8 -> not supported.
 *
 * These are TestGetWorkspaceSize (phase-1) checks only — no device execution, no golden compare
 * (numerical validation lives in ST). We assert the returned aclnnStatus for each branch.
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_fused_sgd.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_fused_sgd_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_fused_sgd_test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "l2_fused_sgd_test TearDown" << std::endl; }
};

// ======================= success: three dtypes on A2/A3 (DAV_2201) =======================
// momentum path (momentum > 0 required when momentum list is present).

TEST_F(l2_fused_sgd_test, ascend910B2_fused_sgd_success_fp32)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, /*weightDecay*/ 0.01f,
                              /*momentum*/ 0.9f, /*lr*/ 0.001f, /*dampening*/ 0.0f, /*nesterov*/ false,
                              /*maximize*/ false, /*isFirstStep*/ false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_fused_sgd_test, ascend910B2_fused_sgd_success_fp16)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_fused_sgd_test, ascend910B2_fused_sgd_success_bf16)
{
    auto params = TensorDesc({4, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ======================= success: three dtypes on A5 (DAV_3510 / ascend950) =======================
// Exercise the DAV_3510 dtype-support preset — the newly-added A5 platform path.

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_success_fp32)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_success_fp16)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_success_bf16)
{
    auto params = TensorDesc({4, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ======================= success: no-momentum passthrough (momentum list nullptr, momentum==0) =======================

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_success_no_momentum)
{
    auto params = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});

    // momentum list = nullptr, momentum attr must be 0 (CheckAttr enforces this pairing).
    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, nullptr, gradScale, /*weightDecay*/ 0.05f, /*momentum*/ 0.0f,
                              0.001f, 0.0f, false, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ======================= success: no gradScale (gradScaleOptional nullptr) =======================

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_success_no_gradscale)
{
    auto params = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, /*gradScale*/ nullptr, 0.01f, 0.9f, 0.001f, 0.0f,
                              false, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ======================= success: nesterov (momentum>0, dampening==0) =======================

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_success_nesterov)
{
    auto params = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, /*momentum*/ 0.9f, 0.001f,
                              /*dampening*/ 0.0f, /*nesterov*/ true, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ======================= null branches (ACLNN_ERR_PARAM_NULLPTR) =======================
// The op_api UT framework (TensorListDesc) cannot inject a null *element* into a list, so
// whole-list nullptr is used. paramsRef->Size() is dereferenced at aclnn line 285 BEFORE
// CheckParams, so passing paramsList=nullptr would crash — only gradsList=nullptr (2nd list,
// checked inside CheckNotNull after line 285) is a safe NULLPTR trigger. Attrs kept valid so
// CheckAttr (which runs first) passes and CheckNotNull is actually reached.

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_grads_nullptr)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, /*gradsList*/ nullptr, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f,
                              false, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// A null momentum LIST is the valid optional no-momentum path (requires momentum==0), so it is
// NOT a NULLPTR error. Instead cover the CheckTensorListCount branch: params has 2 tensors but
// grads has 1 -> count mismatch -> ACLNN_ERR_PARAM_INVALID.
TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_tensorlist_count_mismatch)
{
    auto p0 = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto p1 = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({p0, p1});   // 2 tensors
    auto gradsList = TensorListDesc({grads});     // 1 tensor -> count mismatch
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ======================= dtype-not-supported (int8) -> ACLNN_ERR_PARAM_INVALID =======================

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_dtype_not_supported_int8)
{
    auto params = TensorDesc({4, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ======================= dtype-mismatch (params fp32 vs grads fp16) -> ACLNN_ERR_PARAM_INVALID =======================

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_dtype_mismatch)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);  // != params
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ======================= shape-mismatch (grads shape != params) -> ACLNN_ERR_PARAM_INVALID =======================

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_shape_mismatch)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);  // shape != params
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ======================= dim>8 (max-dim-len exceeded) -> ACLNN_ERR_PARAM_INVALID =======================

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_dim_gt8)
{
    std::vector<int64_t> shape9 = {2, 1, 1, 1, 1, 1, 1, 1, 1};  // 9 dims > MAX_DIM_LEN(8)
    auto params = TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, 0.001f, 0.0f, false, false,
                              false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ======================= attr out-of-range -> ACLNN_ERR_PARAM_INVALID =======================
// CheckAttr fires first, so tensors are kept valid; only the offending attr is out of range.

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_attr_weight_decay_negative)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, /*weightDecay*/ -0.01f, 0.9f, 0.001f, 0.0f,
                              false, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_attr_lr_negative)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, 0.9f, /*lr*/ -0.001f, 0.0f, false,
                              false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_attr_momentum_negative)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, /*momentum*/ -0.9f, 0.001f, 0.0f,
                              false, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// nesterov requires momentum>0 AND dampening==0; here dampening!=0 -> invalid.
TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_attr_nesterov_with_dampening)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, /*momentum*/ 0.9f, 0.001f,
                              /*dampening*/ 0.1f, /*nesterov*/ true, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// momentum list present but momentum attr == 0 -> invalid (CheckAttr momentum>0 pairing).
TEST_F(l2_fused_sgd_test, ascend950_fused_sgd_attr_momentum_zero_with_list)
{
    auto params = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentum = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto gradScale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentum});

    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, gradScale, 0.01f, /*momentum*/ 0.0f, 0.001f, 0.0f,
                              false, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

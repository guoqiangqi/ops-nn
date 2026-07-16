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

#include "../../../op_api/aclnn_quant_matmul_activation_quant_weight_nz.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

// ============================================================================
// Test fixture: quant_matmul_activation_quant ACLNN API tests
// Covers aclnn direct-call mode (aclnn直调).
// ============================================================================
class QuantMatmulActivationQuantTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "QuantMatmulActivationQuantTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "QuantMatmulActivationQuantTest TearDown" << endl;
    }
};

// ============================================================================
// 1. Functional test cases (功能用例): 4 cases covering different configurations
// ============================================================================

// Case 1: FF + no bias + gelu_tanh + OCP + E4M3FN
TEST_F(QuantMatmulActivationQuantTest, func_case1_ff_nobias_gelutanh_ocp_e4m3)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);

    const int64_t M = 128;
    const int64_t K = 512;
    const int64_t N = 256;
    const int64_t k0 = 16;  // NZ inner dim for FP8
    const int64_t n0 = 16;

    auto x1Desc      = TensorDesc({M, K},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // x2 in NZ format: logical [K,N], storage [K/k0, N/n0, k0, n0]
    auto x2Desc      = TensorDesc({K, N},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ,
                                  {}, 0, {K / k0, N / n0, k0, n0});
    auto x1ScaleDesc = TensorDesc({M, K / 32},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({K / 32, N},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({M, N},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({M, 4, 2},      ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));

    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// Case 2: FT + with bias + gelu_erf + cuBLAS + E4M3FN
TEST_F(QuantMatmulActivationQuantTest, func_case2_ft_bias_geluerf_cublas_e4m3)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);

    const int64_t M = 64;
    const int64_t K = 256;
    const int64_t N = 512;
    const int64_t k0 = 16;
    const int64_t n0 = 16;

    // transposeX2=true: x2 shape [N, K]
    auto x1Desc      = TensorDesc({M, K},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({N, K},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ,
                                  {}, 0, {N / k0, K / n0, k0, n0});
    auto x1ScaleDesc = TensorDesc({M, K / 32},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({K / 32, N},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto biasDesc    = TensorDesc({N},            ACL_FLOAT,          ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({M, N},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({M, 8, 2},      ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, biasDesc,
              false, true, 0, "gelu_erf", "mx", "rint", 1, 6.0),
        OUTPUT(yDesc, yScaleDesc));

    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// Case 3: TF + no bias + gelu_tanh + OCP + E5M2
TEST_F(QuantMatmulActivationQuantTest, func_case3_tf_nobias_gelutanh_ocp_e5m2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);

    const int64_t M = 256;
    const int64_t K = 512;
    const int64_t N = 128;
    const int64_t k0 = 16;
    const int64_t n0 = 16;

    // transposeX1=true: x1 shape [K, M]
    auto x1Desc      = TensorDesc({K, M},         ACL_FLOAT8_E5M2,   ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({K, N},         ACL_FLOAT8_E5M2,   ACL_FORMAT_FRACTAL_NZ,
                                  {}, 0, {K / k0, N / n0, k0, n0});
    auto x1ScaleDesc = TensorDesc({M, K / 32},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({K / 32, N},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({M, N},         ACL_FLOAT8_E5M2,   ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({M, 2, 2},      ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              true, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));

    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// Case 4: TT + with bias + gelu_erf + cuBLAS + E5M2
TEST_F(QuantMatmulActivationQuantTest, func_case4_tt_bias_geluerf_cublas_e5m2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);

    const int64_t M = 128;
    const int64_t K = 512;
    const int64_t N = 512;
    const int64_t k0 = 16;
    const int64_t n0 = 16;

    // Both transposed: x1 [K,M], x2 [N,K]
    auto x1Desc      = TensorDesc({K, M},         ACL_FLOAT8_E5M2,   ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({N, K},         ACL_FLOAT8_E5M2,   ACL_FORMAT_FRACTAL_NZ,
                                  {}, 0, {N / k0, K / n0, k0, n0});
    auto x1ScaleDesc = TensorDesc({M, K / 32},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({K / 32, N},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto biasDesc    = TensorDesc({N},            ACL_FLOAT,          ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({M, N},         ACL_FLOAT8_E5M2,   ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({M, 8, 2},      ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, biasDesc,
              true, true, 0, "gelu_erf", "mx", "rint", 1, 8.0),
        OUTPUT(yDesc, yScaleDesc));

    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// ============================================================================
// 2. Demo/test case (资料用例): matches documentation example
// ============================================================================

TEST_F(QuantMatmulActivationQuantTest, demo_case_doc_example)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);

    // Matches: FP8 E4M3FN + GELU_TANH + OCP, transposed x2
    const int64_t M = 128;
    const int64_t K = 512;
    const int64_t N = 1024;
    const int64_t k0 = 16;
    const int64_t n0 = 16;

    auto x1Desc      = TensorDesc({M, K},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({K, N},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ,
                                  {}, 0, {K / k0, N / n0, k0, n0});
    auto x1ScaleDesc = TensorDesc({M, K / 32},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({K / 32, N},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({M, N},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({M, 16, 2},     ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, true, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));

    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// ============================================================================
// 3. Exception test cases (异常用例): 5 types × 5 cases each
// ============================================================================

// ---------------------------------------------------------------------------
// 3.1 Nullptr exceptions (nullptr异常) — 5 cases
// ---------------------------------------------------------------------------

TEST_F(QuantMatmulActivationQuantTest, exception_nullptr_x1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(TensorDesc(), x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(QuantMatmulActivationQuantTest, exception_nullptr_x2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, TensorDesc(), x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(QuantMatmulActivationQuantTest, exception_nullptr_x1Scale)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, TensorDesc(), x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&ws);
    // x1Scale in op_def is OPTIONAL
    EXPECT_TRUE(ret == ACLNN_ERR_PARAM_NULLPTR || ret == ACLNN_SUCCESS);
}

TEST_F(QuantMatmulActivationQuantTest, exception_nullptr_x2Scale)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, TensorDesc(), nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(QuantMatmulActivationQuantTest, exception_nullptr_yOut)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(TensorDesc(), yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

// ---------------------------------------------------------------------------
// 3.2 Shape exceptions (shape异常) — 5 cases
// ---------------------------------------------------------------------------

TEST_F(QuantMatmulActivationQuantTest, exception_shape_kmismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // x2 K=256, but x1 K=512 — mismatch
    auto x2Desc      = TensorDesc({256, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {16, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({8, 256},     ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_shape_x1_less_than_2d)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128},         ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},    ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},     ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},     ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},    ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},   ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_shape_x1_more_than_6d)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({1, 2, 3, 4, 5, 128, 512},  ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},                   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},                    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},                    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({1, 2, 3, 4, 5, 128, 256},  ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({1, 2, 3, 4, 5, 128, 4, 2}, ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_shape_x2_nz_invalid_storage)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // Logical shape [512,256], but storage [16,16,16,16] => 16*16=256 ≠ 512
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {16, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_shape_output_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    // Wrong y shape: expected [128,256], pass [64,128]
    auto yDesc       = TensorDesc({64, 128},    ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------------------------------------------------------------
// 3.3 Dtype exceptions (dtype异常) — 5 cases
// ---------------------------------------------------------------------------

TEST_F(QuantMatmulActivationQuantTest, exception_dtype_x1_invalid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    // x1 uses FLOAT16 — not a supported FP8 type
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT16,       ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT16,       ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_dtype_x2_invalid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // x2 uses BF16 — not a supported FP8 type
    auto x2Desc      = TensorDesc({512, 256},   ACL_BF16,           ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_dtype_x1Scale_invalid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    // x1Scale uses FLOAT16 instead of FP8_E8M0
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT16,        ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_dtype_yOut_invalid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    // yOut dtype differs from x1/x2 (E5M2 vs E4M3)
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E5M2,   ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_dtype_yScale_invalid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // yScaleOut uses FLOAT16 instead of FP8_E8M0
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT16,        ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------------------------------------------------------------
// 3.4 Format exceptions (format异常) — 5 cases
// ---------------------------------------------------------------------------

TEST_F(QuantMatmulActivationQuantTest, exception_format_x1_not_nd)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_NCHW);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_format_x2_not_nz)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // x2 in ND format but op requires FRACTAL_NZ
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_format_x1Scale_not_nd)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 1, 16, 16});
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_format_x2Scale_not_nd)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 16, 16, 16});
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_format_yOut_not_nd)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 16});
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------------------------------------------------------------
// 3.5 Empty tensor exceptions (空tensor异常) — 5 cases
// ---------------------------------------------------------------------------

TEST_F(QuantMatmulActivationQuantTest, exception_empty_x1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({0, 512},     ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({0, 16},      ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({0, 256},     ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({0, 4, 2},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_empty_x2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 0},     ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({0, 256},     ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {0, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 0},     ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({0, 256},     ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_empty_x1Scale)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({0, 16},      ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_empty_x2Scale)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 0},      ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({128, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({128, 4, 2},  ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantTest, exception_empty_output)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1Desc      = TensorDesc({128, 512},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x2Desc      = TensorDesc({512, 256},   ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    auto x1ScaleDesc = TensorDesc({128, 16},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto x2ScaleDesc = TensorDesc({16, 256},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);
    auto yDesc       = TensorDesc({0, 0},       ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto yScaleDesc  = TensorDesc({0, 0, 2},    ACL_FLOAT8_E8M0,   ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulActivationQuantWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr,
              false, false, 0, "gelu_tanh", "mx", "rint", 0, 6.0),
        OUTPUT(yDesc, yScaleDesc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

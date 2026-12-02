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
#include <float.h>
#include <gmock/gmock.h>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_transpose_quant_batch_mat_mul.h"

#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/inner/types.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;
using namespace std;

class l2_transpose_quant_batch_mat_mul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_transpose_quant_batch_mat_mul_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_transpose_quant_batch_mat_mul_test TearDown" << endl; }
};

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_01)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 1; // FP16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_02)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 1; // FP16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_03)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 27; // BF16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_04)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 27; // BF16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_05)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 35;
    int64_t K = 192;
    int64_t N = 744;
    int64_t Batch = 32;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 2, 1};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc({35, 32, 3, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({32, 744, 3, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 27; // BF16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_success_fp8_expect)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_hifp8_x1scale_null)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, nullptr, x2Scale_desc, 1, 0, p1, p2, py, 1), OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_hifp8_bf16_out)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, nullptr, x2Scale_desc, 27, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mx_groupsize)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M, Batch, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({Batch, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    int64_t groupSize = 32;
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, groupSize, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mx_weight_nz)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t B = 16;
    int64_t K0 = 16;
    int64_t N0 = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0,
                                    {B, N / N0, K / K0, K0, N0});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    int64_t groupSize = 32;
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, groupSize, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// HIFP4 only exists on Ascend960PR/DT. On DAV_3510 the aclnn entry must reject it with
// ACLNN_ERR_PARAM_INVALID instead of falling through to tiling or a missing kernel.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_hifp4_rejected)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32, 16, 4, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({16, 4, 64, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 64, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// On Ascend960PR/DT the aclnn entry must let HIFP4 through to tiling.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav9201_tqbmm_hifp4_accepted)
{
    op::NpuArchManager archManager(Ops::Base::DAV_9201);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32, 16, 4, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({16, 4, 64, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 64, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_empty)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({0}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_perm_x1)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_bias)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, bias_desc, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_batch_split)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 2),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_fp8_k)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// UT-EVEN-N-001 (v005 R-EVEN-N-007): MXFP4 x permX2 = [0, 1, 2] packs two fp4 values per byte along
// N, so the logical N must be even. An odd N must be rejected in GetWorkspaceSize with
// ACLNN_ERR_PARAM_INVALID (161002), before any executor is created.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mxfp4_perm012_odd_n_rejected)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t kM = 16;
    constexpr int64_t kBatch = 4;
    constexpr int64_t kK = 64;
    constexpr int64_t kNumGroup = 1; // kK / 64
    for (const int64_t oddN : {int64_t{127}, int64_t{3}, int64_t{1}}) {
        TensorDesc x1_desc = TensorDesc({kM, kBatch, kK}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({kBatch, kK, oddN}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
        TensorDesc x1Scale_desc = TensorDesc({kM, kBatch, kNumGroup, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        TensorDesc x2Scale_desc = TensorDesc({kBatch, kNumGroup, oddN, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({kM, kBatch, oddN}, ACL_BF16, ACL_FORMAT_ND);
        auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
        auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
        auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
        auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                            INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                            OUTPUT(out_desc));
        uint64_t ws = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
    }
}

// UT-EVEN-N-001 zero-trigger companions: even N is unaffected, and the check is limited to the
// 4-bit packed dtype - 1-byte dtypes (MXFP8 / HIFP8) keep odd N legal. permX2 = [0, 2, 1] maps
// the packed axis to K, not N, so an odd N there is also untouched.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mxfp4_perm012_even_n_and_1byte_odd_n_accepted)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t kM = 16;
    constexpr int64_t kBatch = 4;
    constexpr int64_t kK = 64;
    constexpr int64_t kNumGroup = 1;
    const auto build = [&kM, &kBatch, &kK, &kNumGroup](aclDataType dtype, int64_t n, std::vector<int64_t> permX2,
                                                       aclDataType scaleDtype, std::vector<int64_t> x2ScaleShape,
                                                       std::vector<int64_t> x1ScaleShape) {
        TensorDesc x1_desc = TensorDesc({kM, kBatch, kK}, dtype, ACL_FORMAT_ND);
        // permX2 = [0, 1, 2]: x2 is given as [B, K, N]; permX2 = [0, 2, 1]: x2 is given as [B, N, K].
        const bool packedAxisIsK = permX2[2] == 1;
        TensorDesc x2_desc = TensorDesc(
            packedAxisIsK ? std::vector<int64_t>{kBatch, n, kK} : std::vector<int64_t>{kBatch, kK, n}, dtype,
            ACL_FORMAT_ND);
        TensorDesc x1Scale_desc = TensorDesc(x1ScaleShape, scaleDtype, ACL_FORMAT_ND);
        TensorDesc x2Scale_desc = TensorDesc(x2ScaleShape, scaleDtype, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({kM, kBatch, n}, ACL_BF16, ACL_FORMAT_ND);
        auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
        auto p2 = IntArrayDesc(permX2);
        auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
        auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                            INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                            OUTPUT(out_desc));
        uint64_t ws = 0;
        return ut.TestGetWorkspaceSize(&ws);
    };
    // MXFP4, permX2 = [0, 1, 2], even N: not rejected.
    EXPECT_NE(build(ACL_FLOAT4_E2M1, 128, {0, 1, 2}, ACL_FLOAT8_E8M0, {kBatch, kNumGroup, 128, 2},
                    {kM, kBatch, kNumGroup, 2}),
              ACLNN_ERR_PARAM_INVALID);
    // MXFP4, permX2 = [0, 2, 1], odd N: the packed axis is K, N is not constrained.
    EXPECT_NE(build(ACL_FLOAT4_E2M1, 127, {0, 2, 1}, ACL_FLOAT8_E8M0, {kBatch, 127, kNumGroup, 2},
                    {kM, kBatch, kNumGroup, 2}),
              ACLNN_ERR_PARAM_INVALID);
    // MXFP8 (1 byte per value), permX2 = [0, 1, 2], odd N: no fp4x2 packing, not rejected.
    EXPECT_NE(build(ACL_FLOAT8_E4M3FN, 127, {0, 1, 2}, ACL_FLOAT8_E8M0, {kBatch, kNumGroup, 127, 2},
                    {kM, kBatch, kNumGroup, 2}),
              ACLNN_ERR_PARAM_INVALID);
    // HIFP8 (1 byte per value), permX2 = [0, 1, 2], odd N (the 041~048 shape, N = 513): not rejected.
    EXPECT_NE(build(ACL_HIFLOAT8, 513, {0, 1, 2}, ACL_UINT64, {513}, {1}), ACLNN_ERR_PARAM_INVALID);
}

// UT-EVEN-N-003 (v005 OD-501 = A): the N-even constraint also covers HIFP4 (4-bit packed dtype).
// On DAV_9201 (Ascend960PR), where HIFP4 is allowed, an odd N must be rejected by the same check.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav9201_tqbmm_hifp4_perm012_odd_n_rejected)
{
    op::NpuArchManager archManager(Ops::Base::DAV_9201);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 127}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32, 16, 4, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({16, 4, 127, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 127}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
    // Even N keeps HIFP4 accepted on DAV_9201 (the dav9201_tqbmm_hifp4_accepted baseline shape).
    TensorDesc x2Even_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2ScaleEven_desc = TensorDesc({16, 4, 64, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc outEven_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto utEven = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                            INPUT(x1_desc, x2Even_desc, nullptr, x1Scale_desc, x2ScaleEven_desc, 1, 0, p1, p2, py, 1),
                            OUTPUT(outEven_desc));
    uint64_t wsEven = 0;
    EXPECT_NE(utEven.TestGetWorkspaceSize(&wsEven), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, unsupported_soc)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "quant/quant_max/op_api/aclnn_quant_max.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

class l2QuantMaxTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "l2QuantMaxTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "l2QuantMaxTest TearDown" << std::endl;
    }
};

// Test null input x
TEST_F(l2QuantMaxTest, l2_quant_max_null_x)
{
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = nullptr;
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// Test null scale
TEST_F(l2QuantMaxTest, l2_quant_max_null_scale)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = nullptr;
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// Test null y
TEST_F(l2QuantMaxTest, l2_quant_max_null_y)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = nullptr;
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// Test null amax
TEST_F(l2QuantMaxTest, l2_quant_max_null_amax)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// Test unsupported dtype
TEST_F(l2QuantMaxTest, l2_quant_max_unsupported_dtype)
{
    auto xDesc = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test invalid dstType
TEST_F(l2QuantMaxTest, l2_quant_max_invalid_dst_type)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = -1;  // invalid dstType
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test basic FP32 to FP8_E5M2
TEST_F(l2QuantMaxTest, l2_quant_max_fp32_to_fp8_e5m2)
{
    auto xDesc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;  // FP8_E5M2
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test FP16 to FP8
TEST_F(l2QuantMaxTest, l2_quant_max_fp16_to_fp8)
{
    auto xDesc = TensorDesc({64, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({64, 32}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test BF16 to FP8
TEST_F(l2QuantMaxTest, l2_quant_max_bf16_to_fp8)
{
    auto xDesc = TensorDesc({16, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({16, 8}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test empty tensor
TEST_F(l2QuantMaxTest, l2_quant_max_empty_tensor)
{
    auto xDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({0}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test FP32 to FP8_E4M3FN (dstType = 2)
TEST_F(l2QuantMaxTest, l2_quant_max_fp32_to_fp8_e4m3fn)
{
    auto xDesc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 2;  // FP8_E4M3FN
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test FP16 to FP8_E4M3FN (dstType = 2)
TEST_F(l2QuantMaxTest, l2_quant_max_fp16_to_fp8_e4m3fn)
{
    auto xDesc = TensorDesc({64, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({64, 32}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 2;  // FP8_E4M3FN
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test BF16 to FP8_E4M3FN (dstType = 2)
TEST_F(l2QuantMaxTest, l2_quant_max_bf16_to_fp8_e4m3fn)
{
    auto xDesc = TensorDesc({16, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({16, 8}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 2;  // FP8_E4M3FN
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test FP32 to HIFLOAT8 (dstType = 0)
TEST_F(l2QuantMaxTest, l2_quant_max_fp32_to_hifloat8)
{
    auto xDesc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({128}, ACL_HIFLOAT8, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 0;  // HIFLOAT8
    char roundMode[] = "Round";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test FP16 to HIFLOAT8 (dstType = 0) with Round mode
TEST_F(l2QuantMaxTest, l2_quant_max_fp16_to_hifloat8_round)
{
    auto xDesc = TensorDesc({64, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({64, 32}, ACL_HIFLOAT8, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 0;  // HIFLOAT8
    char roundMode[] = "Round";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test BF16 to HIFLOAT8 (dstType = 0) with Hybrid mode
TEST_F(l2QuantMaxTest, l2_quant_max_bf16_to_hifloat8_hybrid)
{
    auto xDesc = TensorDesc({16, 8}, ACL_BF16, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({16, 8}, ACL_HIFLOAT8, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 0;  // HIFLOAT8
    char roundMode[] = "Hybrid";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test dstType out of valid range (dstType = 3)
TEST_F(l2QuantMaxTest, l2_quant_max_dst_type_out_of_range)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 3;  // out of valid range [0, 2]
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test 8-dimension tensor (max supported rank)
TEST_F(l2QuantMaxTest, l2_quant_max_8dim_tensor)
{
    auto xDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;  // FP8_E5M2
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

// Test scale with non-FLOAT dtype (should fail)
TEST_F(l2QuantMaxTest, l2_quant_max_invalid_scale_dtype)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);  // scale should be FLOAT
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test large shape tensor
TEST_F(l2QuantMaxTest, l2_quant_max_large_shape)
{
    auto xDesc = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({1024, 1024}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto amaxDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    int64_t dstType = 1;
    char roundMode[] = "Rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}
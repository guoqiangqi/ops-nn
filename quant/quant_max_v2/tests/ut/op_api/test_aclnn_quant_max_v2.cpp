/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "quant/quant_max_v2/op_api/aclnn_quant_max_v2.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

namespace {

constexpr int64_t DST_TYPE_HIFLOAT8 = 34;
constexpr int64_t DST_TYPE_FLOAT8_E5M2 = 35;
constexpr int64_t DST_TYPE_FLOAT8_E4M3FN = 36;

class l2QuantMaxV2Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2QuantMaxV2Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "l2QuantMaxV2Test TearDown" << std::endl; }
};

} // namespace

// Test null input x
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_null_x)
{
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = nullptr;
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// amax is now a mandatory output, so a null amax is a null-pointer error rather than a value error.
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_null_amax)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = nullptr;
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// Test null y
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_null_y)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = nullptr;
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// Dynamic quantization requires yScaleOutOptional to be supplied.
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_dynamic_requires_yscale)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, nullptr, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Static quantization must not be handed a yScale output.
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_static_rejects_yscale)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test unsupported x dtype (INT32)
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_unsupported_dtype)
{
    auto xDesc = TensorDesc({6, 128}, ACL_INT32, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test invalid dstType
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_invalid_dst_type)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, -1, 448.0f, y, amax,
                                                             yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test dstType out of valid range
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_dst_type_out_of_range)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, 37, 448.0f, y, amax,
                                                             yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// dst_type_max must fit the destination type; 32768 cannot be represented by FLOAT8_E4M3FN (max 448).
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_dst_type_max_out_of_range)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E4M3FN,
                                                             32768.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test invalid scale dtype (should be FLOAT)
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_invalid_scale_dtype)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test invalid groupList dtype (should be INT64)
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_invalid_group_list_dtype)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test y shape != x shape
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_y_shape_mismatch)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({128, 6}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test amax dtype != x dtype
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_amax_dtype_mismatch)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test roundMode mismatch: FLOAT8_E5M2 + "round"
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_roundmode_mismatch_e5m2)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "round";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test roundMode mismatch: HIFLOAT8 + "rint"
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_roundmode_mismatch_hifloat8)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_HIFLOAT8,
                                                             32768.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// Test roundMode nullptr
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_roundmode_nullptr)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char* roundMode = nullptr;
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// Test y dtype mismatch with dstType
TEST_F(l2QuantMaxV2Test, l2_quant_max_v2_y_dtype_mismatch_dsttype)
{
    auto xDesc = TensorDesc({6, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto groupListDesc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND);
    auto yDesc = TensorDesc({6, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto amaxDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto yScaleDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    aclTensor* x = xDesc.ToAclTypeRawPtr();
    aclTensor* scale = scaleDesc.ToAclTypeRawPtr();
    aclTensor* groupList = groupListDesc.ToAclTypeRawPtr();
    char roundMode[] = "rint";
    aclTensor* y = yDesc.ToAclTypeRawPtr();
    aclTensor* amax = amaxDesc.ToAclTypeRawPtr();
    aclTensor* yScale = yScaleDesc.ToAclTypeRawPtr();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // dstType says E5M2 (35) but y is HIFLOAT8.
    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x, scale, groupList, roundMode, DST_TYPE_FLOAT8_E5M2,
                                                             448.0f, y, amax, yScale, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

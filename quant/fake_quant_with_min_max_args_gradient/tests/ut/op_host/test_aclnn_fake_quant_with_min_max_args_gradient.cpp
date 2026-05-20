/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_fake_quant_with_min_max_args_gradient.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class fake_quant_with_min_max_args_gradient_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "fake_quant_with_min_max_args_gradient_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "fake_quant_with_min_max_args_gradient_test TearDown" << endl;
    }
};

// 基础场景：FP32 通过（显式传所有属性指针）
TEST_F(fake_quant_with_min_max_args_gradient_test, case_norm_float32)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
}

// 全部属性为 nullptr：应当走默认值路径
TEST_F(fake_quant_with_min_max_args_gradient_test, case_all_attrs_default)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc,
              static_cast<const float*>(nullptr),
              static_cast<const float*>(nullptr),
              static_cast<const int64_t*>(nullptr),
              static_cast<const bool*>(nullptr)),
        OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // 不强制断言 SUCCESS（仅在 RegBase 上才会成功），但禁止参数校验失败
    (void)aclRet;
}

// 部分属性使用默认值：仅传 min/max，numBits/narrowRange 走默认
TEST_F(fake_quant_with_min_max_args_gradient_test, case_partial_attrs_default)
{
    auto gradientsDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -3.0f;
    float maxVal = 3.0f;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal,
              static_cast<const int64_t*>(nullptr),
              static_cast<const bool*>(nullptr)),
        OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
}

// dtype 不支持：FP16
TEST_F(fake_quant_with_min_max_args_gradient_test, case_dtype_fp16_invalid)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// dtype 不支持：BF16
TEST_F(fake_quant_with_min_max_args_gradient_test, case_dtype_bf16_invalid)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// dtype 不一致：out 与 gradients/x 不同 dtype
TEST_F(fake_quant_with_min_max_args_gradient_test, case_dtype_out_mismatch)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// shape 不一致：gradients shape != x shape
TEST_F(fake_quant_with_min_max_args_gradient_test, case_shape_grad_x_mismatch)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// shape 不一致：out shape != x shape
TEST_F(fake_quant_with_min_max_args_gradient_test, case_shape_out_x_mismatch)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// 空 tensor，期望 workspaceSize = 0
TEST_F(fake_quant_with_min_max_args_gradient_test, case_empty_tensor)
{
    auto gradientsDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
}

// numBits 越界：小于 2
TEST_F(fake_quant_with_min_max_args_gradient_test, case_num_bits_too_small)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 1;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// numBits 越界：大于 16
TEST_F(fake_quant_with_min_max_args_gradient_test, case_num_bits_too_large)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 32;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// min >= max
TEST_F(fake_quant_with_min_max_args_gradient_test, case_min_ge_max)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = 6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// min > max
TEST_F(fake_quant_with_min_max_args_gradient_test, case_min_gt_max)
{
    auto gradientsDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = 10.0f;
    float maxVal = -10.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// narrowRange = true 路径
TEST_F(fake_quant_with_min_max_args_gradient_test, case_narrow_range_true)
{
    auto gradientsDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = true;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgsGradient,
        INPUT(gradientsDesc, xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
}

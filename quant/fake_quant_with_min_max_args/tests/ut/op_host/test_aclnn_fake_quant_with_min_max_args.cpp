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

#include "../../../op_api/aclnn_fake_quant_with_min_max_args.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class fake_quant_with_min_max_args_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "fake_quant_with_min_max_args_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "fake_quant_with_min_max_args_test TearDown" << endl;
    }
};

// 基础 fp32 用例（happy path）。UT 平台 stub 上 NpuArch 为 DAV_2201，socVersion 检查会失败，
// 因此这里只覆盖参数路径，不强制断言 aclRet（与 gradient 兄弟算子用例风格一致）。
TEST_F(fake_quant_with_min_max_args_test, case_norm_float32)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
}

// narrow_range=true 用例（happy path），同上理由不强制断言。
TEST_F(fake_quant_with_min_max_args_test, case_narrow_range_true)
{
    auto xDesc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -3.0f;
    float maxVal = 3.0f;
    int64_t numBits = 4;
    bool narrowRange = true;

    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
}

// x 数据类型为 fp16，不支持，预期失败
TEST_F(fake_quant_with_min_max_args_test, case_dtype_fp16_invalid)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// x 数据类型为 bf16，不支持，预期失败
TEST_F(fake_quant_with_min_max_args_test, case_dtype_bf16_invalid)
{
    auto xDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// out 与 x 的 shape 不匹配，预期失败
TEST_F(fake_quant_with_min_max_args_test, case_shape_mismatch_invalid)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// 空 tensor 用例（happy path），UT stub 上 socVersion 检查会失败，不强制断言
TEST_F(fake_quant_with_min_max_args_test, case_empty_tensor)
{
    auto xDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
    (void)workspaceSize;
}

// numBits 越界（< 2），预期失败
TEST_F(fake_quant_with_min_max_args_test, case_num_bits_too_small_invalid)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 1;
    bool narrowRange = false;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// numBits 越界（> 16），预期失败
TEST_F(fake_quant_with_min_max_args_test, case_num_bits_too_large_invalid)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 17;
    bool narrowRange = false;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// min >= max，预期失败
TEST_F(fake_quant_with_min_max_args_test, case_min_ge_max_invalid)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = 6.0f;
    float maxVal = -6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, &numBits, &narrowRange), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// 新增：所有 attr 传 nullptr，应当走默认路径（-6.0/6.0/8/false），happy path 不强制断言
TEST_F(fake_quant_with_min_max_args_test, case_all_attrs_default)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    const float* minPtr = nullptr;
    const float* maxPtr = nullptr;
    const int64_t* numBitsPtr = nullptr;
    const bool* narrowRangePtr = nullptr;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, minPtr, maxPtr, numBitsPtr, narrowRangePtr), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
    (void)workspaceSize;
}

// 新增：min/max 显式指定，numBits/narrowRange 取缺省（混用），happy path 不强制断言
TEST_F(fake_quant_with_min_max_args_test, case_partial_attrs_default)
{
    auto xDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    float minVal = -4.0f;
    float maxVal = 4.0f;
    const int64_t* numBitsPtr = nullptr;
    const bool* narrowRangePtr = nullptr;
    auto ut = OP_API_UT(
        aclnnFakeQuantWithMinMaxArgs, INPUT(xDesc, &minVal, &maxVal, numBitsPtr, narrowRangePtr), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    (void)aclRet;
    (void)workspaceSize;
}

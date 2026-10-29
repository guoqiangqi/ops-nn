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
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_matmul.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/platform.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;
using namespace op;

class l2_matmul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_matmul_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_matmul_test TearDown" << endl; }
    static void MatMulCommonTest(TensorDesc a_desc, TensorDesc b_desc, TensorDesc out_desc, aclnnStatus expect_status,
                                 int8_t cubeMathType = ALLOW_FP32_DOWN_PRECISION)
    {
        auto ut = OP_API_UT(aclnnMatmul, INPUT(a_desc, b_desc), OUTPUT(out_desc), cubeMathType);

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspace_size = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, expect_status);
        // SAMPLE: precision simulate
        if (expect_status == ACL_SUCCESS) {
            // ut.TestPrecision();  // soc version  2. 二段接口
        }
    }
};

TEST_F(l2_matmul_test, test_middle_shape_fp16)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({10368, 10368}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10368, 10368}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({10368, 10368}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_aligned_fp16_false_false)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_aligned_fp16_true_false)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 16}, 0, {32, 16});
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    cout << "-----------Testing trans_x1 = ture trans_x2 = false ----------" << endl;
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_aligned_fp16_false_true)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_t_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 32}, 0, {16, 32});
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    cout << "-----------Testing trans_x1 = false trans_x2 = true ----------" << endl;
    MatMulCommonTest(a_desc, b_t_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_aligned_fp16_true_true)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 16}, 0, {32, 16});
    TensorDesc b_t_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 32}, 0, {16, 32});
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    cout << "-----------Testing trans_x1 = true trans_x2 = ture ----------" << endl;
    MatMulCommonTest(a_t_desc, b_t_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_aligned_fp32_false_false)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).ValueRange(0, 2);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    cout << "-----------Testing trans_x1 = false trans_x2 = false ----------" << endl;
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_aligned_fp32_true_false)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND, {1, 16}, 0, {32, 16}).ValueRange(0, 2);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    cout << "-----------Testing trans_x1 = true trans_x2 = false ----------" << endl;
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}
TEST_F(l2_matmul_test, test_aligned_fp32_false_true)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).ValueRange(0, 2);
    TensorDesc b_t_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND, {1, 32}, 0, {16, 32}).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.05, 0.05);
    cout << "-----------Testing trans_x1 = false trans_x2 = true ----------" << endl;
    MatMulCommonTest(a_desc, b_t_desc, out_desc, ACL_SUCCESS);
}
TEST_F(l2_matmul_test, test_aligned_fp32_true_true)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).ValueRange(0, 2);
    TensorDesc a_t_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND, {1, 16}, 0, {32, 16}).ValueRange(0, 2);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).ValueRange(0, 2);
    TensorDesc b_t_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND, {1, 32}, 0, {16, 32}).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    cout << "-----------Testing trans_x1 = true trans_x2 = true ----------" << endl;
    MatMulCommonTest(a_t_desc, b_t_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_no_aligned_fp16_false_false)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    TensorDesc b_desc = TensorDesc({16, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({8, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    cout << "-----------Testing trans_x1 = false trans_x2 = false ----------" << endl;
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_no_aligned_fp16_true_false)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 8}, 0, {16, 8}).ValueRange(0, 2);
    TensorDesc b_desc = TensorDesc({16, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({8, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    cout << "-----------Testing trans_x1 = true trans_x2 = false ----------" << endl;
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_no_aligned_fp16_false_true)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    TensorDesc b_t_desc = TensorDesc({16, 8}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 16}, 0, {8, 16}).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({8, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    cout << "-----------Testing trans_x1 = false trans_x2 = true ----------" << endl;
    MatMulCommonTest(a_desc, b_t_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_no_aligned_fp16_true_true)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 8}, 0, {16, 8}).ValueRange(0, 2);
    TensorDesc b_t_desc = TensorDesc({16, 8}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 16}, 0, {8, 16}).ValueRange(0, 2);
    TensorDesc out_desc = TensorDesc({8, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    cout << "-----------Testing trans_x1 = true trans_x2 = true ----------" << endl;
    MatMulCommonTest(a_t_desc, b_t_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_split_k_ND)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({128, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_transpsoe_fail)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_invalid_dtype)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);

    TensorDesc a2_desc = TensorDesc({16, 32}, ACL_BOOL, ACL_FORMAT_ND);
    TensorDesc b2_desc = TensorDesc({16, 32}, ACL_BOOL, ACL_FORMAT_ND);
    TensorDesc out2_desc = TensorDesc({16, 16}, ACL_BOOL, ACL_FORMAT_ND);
    MatMulCommonTest(a2_desc, b2_desc, out2_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_null_ptr_input)
{
    // 使用**Desc描述host api输入输出
    TensorDesc b_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnMatmul,                        // host api第二段接口名称
                        INPUT((aclTensor*)nullptr, b_desc), // host api输入
                        OUTPUT(out_desc),
                        cubeMathType); // host api输出
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size); // todo: check op graph
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_matmul_test, test_empty_tensor)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);

    TensorDesc a2_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b2_desc = TensorDesc({32, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out2_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a2_desc, b2_desc, out2_desc, ACL_SUCCESS);

    TensorDesc a3_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b3_desc = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out3_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a3_desc, b3_desc, out3_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_empty_fp32_d5_d5)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({1, 2, 0, 6, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({0, 1, 1, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({0, 2, 0, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
    TensorDesc a_t_desc2 = TensorDesc({1, 2, 2, 6, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc2 = TensorDesc({2, 1, 1, 6, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc2 = TensorDesc({2, 2, 2, 6, 0}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc2, b_desc2, out_desc2, ACL_SUCCESS);
    TensorDesc a_t_desc3 = TensorDesc({1, 2, 0, 6, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc3 = TensorDesc({0, 1, 1, 0, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc3 = TensorDesc({0, 2, 0, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc3, b_desc3, out_desc3, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_invalid_shape_d1_d1)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_invalid_dtype_i8_fp32_fp32)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_invalid_dtype_i8_fp16_fp32)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({10}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_protome_dtype_fp32_fp16_fp32)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_dot_fp16_d1_d1)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, test_mv_fp16_d2_d1)
TEST_F(l2_matmul_test, test_mv_fp16_d2_d1)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({10, 10}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, test_mv_fp32_d1_d2)
TEST_F(l2_matmul_test, test_mv_fp32_d1_d2)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({10, 10}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp16_d2_d3)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({10, 10}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({2, 10, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 10, 1}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, test_bmm_fp32_d3_d2)
// {
//     // 使用**Desc描述host api输入输出
//     TensorDesc a_t_desc = TensorDesc({3, 10, 10}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc b_desc = TensorDesc({10, 1}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc out_desc = TensorDesc({3, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
//     MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
// }

TEST_F(l2_matmul_test, test_bmm_fp32_d3_d3)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({5, 6, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({5, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp16_mn_1_d3_d3)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({5, 1, 6}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({5, 6, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({5, 1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp16_k_1_d3_d3)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({5, 6, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({5, 1, 6}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({5, 6, 6}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp32_d4_d4)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({1, 5, 6, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({4, 1, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 5, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp16_d3_d4)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({2, 6, 6}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({4, 1, 6, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 2, 6, 1}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp32_d4_d3)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({2, 5, 6, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 5, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp32_fp32_d1_d4)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({4, 1, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, test_bmm_fp32_d5_d1)
// {
//     // 使用**Desc描述host api输入输出
//     TensorDesc a_t_desc = TensorDesc({4, 10, 1, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc b_desc = TensorDesc({6}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc out_desc = TensorDesc({4, 10, 1, 5, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
//     MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
// }
//
// TEST_F(l2_matmul_test, test_bmm_fp32_d6_d2)
// {
//     // 使用**Desc描述host api输入输出
//     TensorDesc a_t_desc = TensorDesc({1, 4, 10, 1, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc b_desc = TensorDesc({6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc out_desc = TensorDesc({1, 4, 10, 1, 5, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
//     MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
// }

TEST_F(l2_matmul_test, test_bmm_fp32_d2_d6)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 4, 10, 1, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 4, 10, 1, 5, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_max_dimentions_fp32_d8_d9)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({1, 1, 1, 1, 1, 1, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 6, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 5, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_bmm_fp32_d8_d8)
{
    TensorDesc a_t_desc = TensorDesc({1, 1, 2, 1, 2, 1, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 1, 1, 2, 1, 1, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1, 2, 2, 2, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp32_d8_d2)
{
    TensorDesc a_t_desc = TensorDesc({1, 2, 1, 1, 2, 1, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({8, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 2, 1, 1, 2, 1, 4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp32_d2_d8)
{
    TensorDesc a_t_desc = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 2, 1, 1, 2, 1, 8, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 2, 1, 1, 2, 1, 4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp32_d7_d7)
{
    TensorDesc a_t_desc = TensorDesc({1, 2, 1, 1, 2, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({2, 1, 1, 2, 1, 8, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 2, 1, 2, 2, 4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_bmm_fp16_d8_d6_broadcast)
{
    TensorDesc a_t_desc = TensorDesc({2, 1, 1, 1, 1, 1, 4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 2, 1, 1, 8, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 1, 1, 2, 1, 1, 4, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_broadcast_fp32_d3_d3)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({1, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({2, 6, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 5, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_broadcast_fp32_d4_d4)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({1, 3, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({3, 1, 6, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3, 3, 5, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_invalid_broadcast_fp32_d4_d4)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({2, 3, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({3, 2, 6, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3, 2, 5, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

// TEST_F(l2_matmul_test, test_invalid_broadcast_fp32_d3_d2)
// {
//     // 使用**Desc描述host api输入输出
//     TensorDesc a_t_desc = TensorDesc({3, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc b_desc = TensorDesc({6, 5}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc out_desc = TensorDesc({3, 5, 5}, ACL_FLOAT, ACL_FORMAT_ND);
//     MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
// }

// TEST_F(l2_matmul_test, test_keeptype_ng)
// {
//     // 使用**Desc描述host api输入输出
//     TensorDesc a_t_desc = TensorDesc({5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc b_desc = TensorDesc({6, 5}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc out_desc = TensorDesc({5, 5}, ACL_FLOAT, ACL_FORMAT_ND);
//     MatMulCommonTest(a_t_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID, KEEP_DTYPE);
// }

TEST_F(l2_matmul_test, test_keeptype_ok)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({5, 6}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({6, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({5, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS, KEEP_DTYPE);
}

TEST_F(l2_matmul_test, test_custom_fault)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_t_desc = TensorDesc({1, 8, 52}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({52, 3, 52}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 8, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, cubeMathType_0_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, cubeMathType_1_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, cubeMathType_2_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, cubeMathType_3_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 3;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 3;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, cubeMathType_0_fp32_fp16)
// {
//     auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
//     int8_t cube_math_type = 0;
//     auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
//
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

TEST_F(l2_matmul_test, cubeMathType_1_fp32_fp16)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, cubeMathType_2_fp32_fp16)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, cubeMathType_3_fp32_fp16)
// {
//     auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
//     int8_t cube_math_type = 3;
//     auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
//
//     uint64_t workspace_size = 3;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// TEST_F(l2_matmul_test, cubeMathType_0_fp16_fp32)
// {
//     auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
//     int8_t cube_math_type = 0;
//     auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
//
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

TEST_F(l2_matmul_test, cubeMathType_1_fp16_fp32)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, cubeMathType_2_fp16_fp32)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, cubeMathType_3_fp16_fp32)
// {
//     auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
//     int8_t cube_math_type = 3;
//     auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
//
//     uint64_t workspace_size = 3;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

// TEST_F(l2_matmul_test, cubeMathType_0_fp32_fp32)
// {
//     auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
//     int8_t cube_math_type = 0;
//     auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
//
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

TEST_F(l2_matmul_test, cubeMathType_1_fp32_fp32)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, cubeMathType_2_fp32_fp32)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, cubeMathType_4_fp32_fp32)
{
    auto tensor_1_desc = TensorDesc({256, 2048}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({2048, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({256, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 4;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// TEST_F(l2_matmul_test, cubeMathType_3_fp32_fp32)
// {
//     auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
//     auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
//     int8_t cube_math_type = 3;
//     auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
//
//     uint64_t workspace_size = 3;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
// }

TEST_F(l2_matmul_test, ascend950_test_mm_slice_invalid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_1_desc = TensorDesc({5, 2, 7}, ACL_FLOAT, ACL_FORMAT_ND, {42, 7, 1}, 21, {210}).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({7, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({15, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER_NULLPTR);
}

TEST_F(l2_matmul_test, ascend950_test_mm_slice_valid)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    op::SetCubeCoreNum(32U);
    auto tensor_1_desc = TensorDesc({5, 3, 7}, ACL_FLOAT, ACL_FORMAT_ND, {42, 7, 1}, 21, {210}).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({7, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({15, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend950_test_mm_slice_k_large)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    op::SetCubeCoreNum(32U);
    // 2D K-slice: view [128, 64], storage [128, 128], K=64, fp16 -> K*dtype=128 bytes >= 32
    auto tensor_1_desc = TensorDesc({128, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {128, 1}, 0, {16384}).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({64, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({128, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend950_test_mm_2d_slice_k_small)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    op::SetCubeCoreNum(32U);
    // 2D K-slice: view [128, 2], storage [128, 18], K=2, fp16 -> K*dtype=4 bytes < 32, should be blocked
    auto tensor_1_desc = TensorDesc({128, 2}, ACL_FLOAT16, ACL_FORMAT_ND, {18, 1}, 0, {2304}).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({2, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({128, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend950_test_mm_3d_slice_k_large)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    op::SetCubeCoreNum(32U);
    // 3D K-slice: view [5, 3, 32], storage [5, 3, 64], K=32, fp16 -> K*dtype=64 bytes >= 32
    auto tensor_1_desc = TensorDesc({5, 3, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {192, 64, 1}, 0, {960}).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({32, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({15, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend950_test_mm_3d_slice_k_small)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    op::SetCubeCoreNum(32U);
    // 3D K-slice: view [5, 3, 2], storage [5, 3, 18], K=2, fp16 -> K*dtype=4 bytes < 32, should be blocked
    auto tensor_1_desc = TensorDesc({5, 3, 2}, ACL_FLOAT16, ACL_FORMAT_ND, {54, 18, 1}, 0, {270}).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({15, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend950_test_bmm_transpose_scene1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    op::SetCubeCoreNum(32U);
    auto tensor_1_desc = TensorDesc({512, 150, 150}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);
    // 原始shape排布k b n 转换后 b k n
    auto tensor_2_desc = TensorDesc({512, 150, 32}, ACL_BF16, ACL_FORMAT_ND, {32, 16384, 1}, 0, {2457600})
                             .ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({512, 150, 32}, ACL_BF16, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend950_test_bmm_transpose_scene2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    op::SetCubeCoreNum(32U);
    auto tensor_1_desc = TensorDesc({512, 150, 150}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);
    // 原始shape排布n b k [32 512 150] 转换后 b k n [512 150 32]
    auto tensor_2_desc = TensorDesc({512, 150, 32}, ACL_BF16, ACL_FORMAT_ND, {150, 1, 76800}, 0, {2457600})
                             .ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({512, 150, 32}, ACL_BF16, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend950_fp16_fp16_fp32_output)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc a_desc = TensorDesc({128, 4096}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    TensorDesc b_desc = TensorDesc({4096, 256}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    TensorDesc out_desc = TensorDesc({128, 256}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS, KEEP_DTYPE);
}

TEST_F(l2_matmul_test, ascend950_bf16_bf16_fp32_output)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc a_desc = TensorDesc({128, 4096}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    TensorDesc b_desc = TensorDesc({4096, 256}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    TensorDesc out_desc = TensorDesc({128, 256}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS, KEEP_DTYPE);
}
// }

// 接口整改异常用例 - 950
TEST_F(l2_matmul_test, matmul_950_FP32_FP32_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = -1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_950_FP32_FP16_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = -1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_950_FP32_BF16_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = -1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_950_FP16_FP16_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = -1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_950_FP16_BF16_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = -1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_950_BF16_BF16_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = -1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 接口整改异常用例 - 310
TEST_F(l2_matmul_test, matmul_310_FP32_FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_310_FP32_FP16_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_310_FP32_FP32_USE_HF32)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 3;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_310_FP32_FP16_USE_HF32)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 3;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, matmul_310_FP32_FP32_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = -1;
    auto ut = OP_API_UT(aclnnMatmul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_self_nz_format_invalid)
{
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_out_nz_format_invalid)
{
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_bmm_fp32_d5_d1)
{
    TensorDesc a_t_desc = TensorDesc({4, 10, 1, 5, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({6}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 10, 1, 5, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    MatMulCommonTest(a_t_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, test_weightnz_unsupported_arch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910);
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 1, 16, 16});
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnMatmulWeightNz, INPUT(a_desc, b_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_weightnz_n_axis_1)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc a_desc = TensorDesc({16, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 1, 16, 16});
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnMatmulWeightNz, INPUT(a_desc, b_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_weightnz_k_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({48, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 3, 16, 16});
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnMatmulWeightNz, INPUT(a_desc, b_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_weightnz_empty_self)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc a_desc = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 1, 16, 16});
    TensorDesc out_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnMatmulWeightNz, INPUT(a_desc, b_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_matmul_test, test_weightnz_310_fp32_nd_keepdtype)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnMatmulWeightNz, INPUT(a_desc, b_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_matmul_test, test_weightnz_fp32_in_fp16_out_keepdtype)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc a_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 1, 16, 16});
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnMatmulWeightNz, INPUT(a_desc, b_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ScSplitK + AL1FullLoad opapi 准入：910B + fp16/bf16 ND + 形状窗内走通
TEST_F(l2_matmul_test, ascend910B_sc_splitk_al1_fullload_fp16_hit)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc a_desc = TensorDesc({128, 9216}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({9216, 16384}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({128, 16384}, ACL_FLOAT16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

TEST_F(l2_matmul_test, ascend910B_sc_splitk_al1_fullload_bf16_b_trans_hit)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc a_desc = TensorDesc({64, 12288}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({12288, 20480}, ACL_BF16, ACL_FORMAT_ND, {1, 12288}, 0, {20480, 12288});
    TensorDesc out_desc = TensorDesc({64, 20480}, ACL_BF16, ACL_FORMAT_ND);
    MatMulCommonTest(a_desc, b_desc, out_desc, ACL_SUCCESS);
}

#include <cstdint>
#include <dlfcn.h>

#include "gtest/gtest.h"
#include "opdev/platform.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"

// 仅预包含 CANN/opdev 头文件；matmul 工程头文件统一放到下方隔离命名空间内，
// 避免与其它 UT TU（如 test_aclnn_batch_matmul.cpp）重复编译 matmul_util.cpp 时产生符号冲突。
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"
#include "level0/fill.h"
#include "level0/mul.h"
#include "level0/padv3.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

namespace matmul_util_whitebox {

namespace l0op {
__attribute__((visibility("hidden"))) const aclTensor* Cast(const aclTensor* self, op::DataType dstDtype,
                                                            aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Fill(const aclTensor* dims, const aclTensor* value,
                                                            const aclIntArray* outShape, aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Mul(const aclTensor* self, const aclTensor* other,
                                                           aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* ReFormat(const aclTensor* x, const op::Format& format,
                                                                aclOpExecutor* executor = nullptr);
__attribute__((visibility("hidden"))) const aclTensor* Reshape(const aclTensor* x, const op::Shape& shape,
                                                               aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Reshape(const aclTensor* x, const aclIntArray* shape,
                                                               aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* TransData(const aclTensor* x, op::Format dstPrimaryFormat,
                                                                 int64_t groups, aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Transpose(const aclTensor* x, const aclIntArray* perm,
                                                                 aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* ViewCopy(const aclTensor* x, const aclTensor* y,
                                                                aclOpExecutor* executor);
__attribute__((visibility("hidden"))) bool MmCheckHitV3Shape(const aclTensor* x1, const aclTensor* x2,
                                                             const aclTensor* bias, const bool transposeX1,
                                                             const bool transposeX2, op::Format mat2_format,
                                                             bool supportSplitK);
} // namespace l0op

#include "../../../../common/op_host/op_api/cube_util.cpp"
#include "../../../../common/op_host/op_api/matmul.cpp"
#include "../../../../common/op_host/op_api/matmul_util.cpp"

namespace l0op {
const aclTensor* Cast(const aclTensor* self, op::DataType, aclOpExecutor*) { return self; }
const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor*) { return x; }
const aclTensor* Fill(const aclTensor*, const aclTensor*, const aclIntArray*, aclOpExecutor*) { return nullptr; }
const aclTensor* Mul(const aclTensor*, const aclTensor*, aclOpExecutor*) { return nullptr; }
const aclTensor* ReFormat(const aclTensor* x, const op::Format& format, aclOpExecutor*)
{
    return (x != nullptr && x->GetStorageFormat() == format) ? x : nullptr;
}
const aclTensor* Reshape(const aclTensor* x, const op::Shape& shape, aclOpExecutor* executor)
{
    op::Shape out = shape;
    int64_t known = 1;
    int64_t inferIdx = -1;
    for (size_t i = 0; i < out.GetDimNum(); i++) {
        if (out.GetDim(i) == -1) {
            inferIdx = static_cast<int64_t>(i);
        } else {
            known *= out.GetDim(i);
        }
    }
    if (inferIdx >= 0) {
        out.SetDim(inferIdx, x->GetViewShape().GetShapeSize() / known);
    }
    return executor->CreateView(x, out, 0);
}
const aclTensor* Reshape(const aclTensor* x, const aclIntArray* shape, aclOpExecutor* executor)
{
    using ReshapeFn = const aclTensor* (*)(const aclTensor*, const aclIntArray*, aclOpExecutor*);
    static ReshapeFn realReshape = reinterpret_cast<ReshapeFn>(
        dlsym(RTLD_DEFAULT, "_ZN4l0op7ReshapeEPK9aclTensorPK11aclIntArrayP13aclOpExecutor"));
    if (realReshape == nullptr) {
        return nullptr;
    }
    return realReshape(x, shape, executor);
}
const aclTensor* TransData(const aclTensor*, op::Format, int64_t, aclOpExecutor*) { return nullptr; }
const aclTensor* Transpose(const aclTensor* x, const aclIntArray*, aclOpExecutor*) { return x; }
const aclTensor* ViewCopy(const aclTensor*, const aclTensor*, aclOpExecutor*) { return nullptr; }
bool MmCheckHitV3Shape(const aclTensor*, const aclTensor*, const aclTensor*, bool, bool, op::Format, bool)
{
    return false;
}
} // namespace l0op

} // namespace matmul_util_whitebox

namespace matmul_util_whitebox {
// CheckAscendCScenario2 定义在 matmul_util.cpp 的匿名命名空间，wrapper 提供直调入口。
bool CallCheckAscendCScenario2(const aclTensor* x1, const aclTensor* x2, const Ops::NN::MmOpInfo& mmOpInfo,
                               bool transposeX1, bool transposeX2)
{
    return CheckAscendCScenario2(x1, x2, mmOpInfo, transposeX1, transposeX2);
}
} // namespace matmul_util_whitebox

namespace matmul_util_whitebox {
// PromoteOutputAndBiasDtype 是 DefaultMatMulRule 的私有方法，UT 编译开启 -fno-access-control。
op::DataType CallPromoteOutputAndBiasDtype(op::DataType outputDtype, op::DataType biasDtype)
{
    Ops::NN::DefaultMatMulRule rule(::NpuArch::DAV_1001);
    return rule.PromoteOutputAndBiasDtype(outputDtype, biasDtype);
}
} // namespace matmul_util_whitebox

using namespace op;

namespace {

constexpr int8_t kCubeMathKeepDtype = 0;

aclTensor* MakeTensor(aclOpExecutor* executor, const std::initializer_list<int64_t>& dims, op::DataType dtype,
                      op::Format format)
{
    return executor->AllocTensor(op::Shape(dims), dtype, format);
}

const aclTensor* MakeViewTensor(aclOpExecutor* executor, op::DataType dtype, const op::Shape& storageShape,
                                const op::Shape& viewShape, const op::Strides& strides)
{
    auto* storage = executor->AllocTensor(storageShape, dtype, op::Format::FORMAT_ND);
    if (storage == nullptr) {
        return nullptr;
    }
    return executor->CreateView(storage, viewShape, storageShape, strides, 0);
}

bool CheckAscendCScenario2Case(
    const std::initializer_list<int64_t>& x1Dims, const std::initializer_list<int64_t>& x2Dims,
    op::DataType x1Dtype = op::DataType::DT_FLOAT16, op::DataType x2Dtype = op::DataType::DT_FLOAT16,
    op::Format selfFormat = op::Format::FORMAT_ND, op::Format mat2Format = op::Format::FORMAT_FRACTAL_NZ,
    op::Format outFormat = op::Format::FORMAT_ND, bool transposeX1 = false, bool transposeX2 = false)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        ADD_FAILURE() << "CREATE_EXECUTOR failed";
        return false;
    }
    auto* executor = uniqueExecutor.get();
    const aclTensor* x1 = MakeTensor(executor, x1Dims, x1Dtype, op::Format::FORMAT_ND);
    const aclTensor* x2 = MakeTensor(executor, x2Dims, x2Dtype, op::Format::FORMAT_ND);
    if (x1 == nullptr || x2 == nullptr) {
        ADD_FAILURE() << "AllocTensor failed";
        return false;
    }
    matmul_util_whitebox::Ops::NN::MmOpInfo mmOpInfo{};
    mmOpInfo.support_info.self_format = selfFormat;
    mmOpInfo.support_info.mat2_format = mat2Format;
    mmOpInfo.support_info.output_format = outFormat;
    return matmul_util_whitebox::CallCheckAscendCScenario2(x1, x2, mmOpInfo, transposeX1, transposeX2);
}

} // namespace

class MatmulUtilWhiteboxTest : public testing::Test {};

// matmul_util.cpp L1631~1660 MultiMulTranspose：仅由 MatmulCommonProcess 在 IsCapableForMultiMul
// （3510 + USE_FP32_ADD + fp32/2D/ND/无 bias 且 m/n/k!=1）命中时调用，公开路径依赖平台与参数组合，
// 此处直接白盒覆盖三个分支。
TEST_F(MatmulUtilWhiteboxTest, MultiMulTranspose_NoTransposeNeeded)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {4, 8}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    const aclTensor* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {4, 8}, {8, 4}, op::Strides{1, 8});
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    bool transposeX2 = false;

    EXPECT_TRUE(matmul_util_whitebox::Ops::NN::MultiMulTranspose(self, mat2, transposeX2, executor));
    EXPECT_FALSE(transposeX2);
}

TEST_F(MatmulUtilWhiteboxTest, MultiMulTranspose_ATransposeOnly)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeViewTensor(executor, op::DataType::DT_FLOAT, {4, 8}, {8, 4}, op::Strides{1, 8});
    const aclTensor* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {4, 8}, {8, 4}, op::Strides{1, 8});
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    bool transposeX2 = false;

    EXPECT_TRUE(matmul_util_whitebox::Ops::NN::MultiMulTranspose(self, mat2, transposeX2, executor));
    EXPECT_FALSE(transposeX2);
}

TEST_F(MatmulUtilWhiteboxTest, MultiMulTranspose_BNotTransposed)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {4, 8}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    const aclTensor* mat2 = MakeTensor(executor, {8, 4}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    bool transposeX2 = false;

    EXPECT_TRUE(matmul_util_whitebox::Ops::NN::MultiMulTranspose(self, mat2, transposeX2, executor));
    EXPECT_TRUE(transposeX2);
}

// ===================== matmul_util.cpp CheckAscendCScenario2 =====================
// CheckAscendCScenario2 L450~478：入口为 CheckMatmulV3Support -> GetMatMulOp，
// 分支依赖 DAV_2201 ScSplitK AL1 全载场景与 DAV_2002(310P) 的 dtype/format/shape 约束。
// 现有公开用例难以稳定构造 310P ND/NZ 组合，此处白盒覆盖各返回分支。

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_ScSplitKAl1FullLoad_Hit)
{
    NpuArchManager archManager(NpuArch::DAV_2201);
    // DAV_2201 + fp16 + 全 ND + m=128/k=9216/n=9472，命中 ScSplitK AL1 全载分支
    EXPECT_TRUE(CheckAscendCScenario2Case({128, 9216}, {9216, 9472}, op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT16,
                                          op::Format::FORMAT_ND, op::Format::FORMAT_ND, op::Format::FORMAT_ND));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_ArchNotDav2002)
{
    NpuArchManager archManager(NpuArch::DAV_2201);
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 4096}, {4096, 4096}, op::DataType::DT_FLOAT16,
                                           op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, op::Format::FORMAT_ND,
                                           op::Format::FORMAT_ND));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_DtypeX1NotFp16)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(
        CheckAscendCScenario2Case({4096, 4096}, {4096, 4096}, op::DataType::DT_BF16, op::DataType::DT_FLOAT16));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_DtypeX2NotFp16)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(
        CheckAscendCScenario2Case({4096, 4096}, {4096, 4096}, op::DataType::DT_FLOAT16, op::DataType::DT_BF16));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_FormatSelfNotNd)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 4096}, {4096, 4096}, op::DataType::DT_FLOAT16,
                                           op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ,
                                           op::Format::FORMAT_FRACTAL_NZ, op::Format::FORMAT_ND));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_FormatMat2NotNz)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 4096}, {4096, 4096}, op::DataType::DT_FLOAT16,
                                           op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, op::Format::FORMAT_ND,
                                           op::Format::FORMAT_ND));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_FormatOutNotNd)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 4096}, {4096, 4096}, op::DataType::DT_FLOAT16,
                                           op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                           op::Format::FORMAT_FRACTAL_NZ, op::Format::FORMAT_FRACTAL_NZ));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_BoundsM)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(CheckAscendCScenario2Case({5505, 4096}, {4096, 4096}));
    EXPECT_FALSE(CheckAscendCScenario2Case({2047, 4096}, {4096, 4096}));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_BoundsK)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 5505}, {4096, 4096}));
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 2047}, {4096, 4096}));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_BoundsN)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 4096}, {4096, 5505}));
    EXPECT_FALSE(CheckAscendCScenario2Case({4096, 4096}, {4096, 2047}));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_InRange_True)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    EXPECT_TRUE(CheckAscendCScenario2Case({4096, 4096}, {4096, 4096}));
}

TEST_F(MatmulUtilWhiteboxTest, CheckAscendCScenario2_TransposeTrue_True)
{
    NpuArchManager archManager(NpuArch::DAV_2002);
    // transposeX1/X2 均为 true 的取值分支：x1 {k,m}、x2 {n,k}
    EXPECT_TRUE(CheckAscendCScenario2Case({3000, 4000}, {4000, 3000}, op::DataType::DT_FLOAT16,
                                          op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                          op::Format::FORMAT_FRACTAL_NZ, op::Format::FORMAT_ND, true, true));
}

// ===================== matmul_util.cpp PromoteOutputAndBiasDtype =====================
// DefaultMatMulRule::PromoteOutputAndBiasDtype L2790~2796 的三条返回分支：
//   1) bias 为 FP32 -> FP32；2) bias 非 FP32 且 output 为 FP32 -> FP32；3) 其余 -> FP16。
TEST_F(MatmulUtilWhiteboxTest, PromoteOutputAndBiasDtype_BiasFp32)
{
    EXPECT_EQ(matmul_util_whitebox::CallPromoteOutputAndBiasDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT),
              op::DataType::DT_FLOAT);
}

TEST_F(MatmulUtilWhiteboxTest, PromoteOutputAndBiasDtype_OutputFp32)
{
    EXPECT_EQ(matmul_util_whitebox::CallPromoteOutputAndBiasDtype(op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16),
              op::DataType::DT_FLOAT);
}

TEST_F(MatmulUtilWhiteboxTest, PromoteOutputAndBiasDtype_BothFp16)
{
    EXPECT_EQ(matmul_util_whitebox::CallPromoteOutputAndBiasDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT16),
              op::DataType::DT_FLOAT16);
}

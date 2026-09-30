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

// 本块直调覆盖 matmul/common/op_host/op_api/matmul_util.cpp 指定段：
// 将 matmul_util.cpp include 进隔离命名空间 mmv3_util_direct_ut，使 static / 私有函数可直接调用；
// 公开入口用例经 so 内同源实现执行，gcov 按源文件路径合并统计。

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "opdev/platform.h"
#include "op_api/op_api_def_nn.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.h"
#include "matmul/mat_mul_v3/op_host/op_api/aclnn_addmm.h"

// 预展开 matmul_util.cpp 的 include，保证隔离命名空间内 include 幂等
#include "matmul/common/op_host/op_api/cube_util.h"
#include "matmul/common/op_host/op_api/matmul.h"
#include "matmul/common/op_host/op_api/matmul_v2tov3.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"
#include "level0/fill.h"
#include "level0/padv3.h"
#include "level0/mul.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "opdev/make_op_executor.h"

namespace mmv3_util_direct_ut {

// l0op 依赖覆写：仅覆写驱动目标函数成功分支所需的 Fill / Transpose / Contiguous，其余经 using 回落到 so 内同源实现。
namespace l0op {
using namespace ::l0op;

const aclTensor* Fill(const aclTensor* dims, const aclTensor* value, const aclIntArray* outShape,
                      aclOpExecutor* executor)
{
    (void)dims;
    (void)value;
    (void)outShape;
    return executor->AllocTensor(op::Shape({1}), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
}

const aclTensor* Transpose(const aclTensor* x, const aclIntArray* perm, aclOpExecutor* executor)
{
    (void)perm;
    (void)executor;
    return x;
}

const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor* executor)
{
    (void)executor;
    return x;
}
} // namespace l0op

namespace Ops {
using namespace ::Ops;
namespace NN {
using namespace ::Ops::NN;
} // namespace NN
} // namespace Ops

#include "matmul/common/op_host/op_api/matmul_util.cpp"
} // namespace mmv3_util_direct_ut

namespace mmv3u = mmv3_util_direct_ut;            // 隔离命名空间内 static 函数别名
namespace mmv3unn = mmv3_util_direct_ut::Ops::NN; // 隔离命名空间内公开函数 / 类型别名

using mmv3unn::MmOpInfo;

namespace {
constexpr int8_t kKeepDtype = op::KEEP_DTYPE;
constexpr int8_t kAllowFp32Down = op::ALLOW_FP32_DOWN_PRECISION;
constexpr int8_t kUseFp16 = op::USE_FP16;
constexpr int8_t kUseHf32 = op::USE_HF32;
constexpr int8_t kUseFp32Add = op::USE_FP32_ADD;

aclTensor* MakeTensor(aclOpExecutor* executor, const std::initializer_list<int64_t>& dims, op::DataType dtype,
                      op::Format format = op::Format::FORMAT_ND)
{
    return executor->AllocTensor(op::Shape(dims), dtype, format);
}

// 构造 2D 视图：viewShape + strides（用于制造 IsTransposeLastTwoDims==true 的转置视图）
const aclTensor* Make2DView(aclOpExecutor* executor, op::DataType dtype, const op::Shape& storageShape,
                            const op::Shape& viewShape, const op::Strides& strides)
{
    auto* storage = executor->AllocTensor(storageShape, dtype, op::Format::FORMAT_ND);
    EXPECT_NE(storage, nullptr);
    return executor->CreateView(storage, viewShape, storageShape, strides, 0);
}

MmOpInfo MakeInfo(int64_t m, int64_t k, int64_t n, int64_t dtypeASize = 2, int64_t aiCoreCnt = 1,
                  bool enableHf32 = false)
{
    MmOpInfo info{};
    info.shapeInfo.mDim = m;
    info.shapeInfo.kDim = k;
    info.shapeInfo.nDim = n;
    info.shapeInfo.dtypeASize = dtypeASize;
    info.shapeInfo.dtypeBSize = dtypeASize;
    info.aiCoreCnt = aiCoreCnt;
    info.enableHf32 = enableHf32;
    info.ori_info.self_format = op::Format::FORMAT_ND;
    info.ori_info.mat2_format = op::Format::FORMAT_ND;
    info.ori_info.output_format = op::Format::FORMAT_ND;
    info.support_info = info.ori_info;
    return info;
}
} // namespace

class MatmulUtilL0Test : public testing::Test {
protected:
    void SetUp() override
    {
        uniqueExecutor_ = std::make_unique<UniqueExecutor>("MatmulUtilL0Test");
        ASSERT_NE(uniqueExecutor_.get(), nullptr);
    }
    aclOpExecutor* Exec() const { return uniqueExecutor_->get(); }

private:
    std::unique_ptr<UniqueExecutor> uniqueExecutor_;
};

TEST_F(MatmulUtilL0Test, ProcessEmptyTensorWithTrans_EmptyOut_NoTrans)
{
    auto* executor = Exec();
    auto* self = MakeTensor(executor, {0, 16}, op::DataType::DT_FLOAT16);
    auto* mat2 = MakeTensor(executor, {16, 32}, op::DataType::DT_FLOAT16);
    auto* out = mmv3u::ProcessEmptyTensorWithTrans(self, mat2, 0, 0, executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape(), op::Shape({0, 32}));
}

TEST_F(MatmulUtilL0Test, ProcessEmptyTensorWithTrans_EmptyOut_TransBoth)
{
    auto* executor = Exec();
    auto* self = MakeTensor(executor, {8, 16}, op::DataType::DT_FLOAT16);
    auto* mat2 = MakeTensor(executor, {0, 8}, op::DataType::DT_FLOAT16);
    auto* out = mmv3u::ProcessEmptyTensorWithTrans(self, mat2, 1, 1, executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape(), op::Shape({16, 0}));
}

TEST_F(MatmulUtilL0Test, ProcessEmptyTensorWithTrans_Fill_NoTrans)
{
    auto* executor = Exec();
    auto* self = MakeTensor(executor, {16, 0}, op::DataType::DT_FLOAT16);
    auto* mat2 = MakeTensor(executor, {0, 32}, op::DataType::DT_FLOAT16);
    auto* out = mmv3u::ProcessEmptyTensorWithTrans(self, mat2, 0, 0, executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape(), op::Shape({1}));
}

TEST_F(MatmulUtilL0Test, ProcessEmptyTensorWithTrans_Fill_TransSelf)
{
    auto* executor = Exec();
    auto* self = MakeTensor(executor, {0, 16}, op::DataType::DT_FLOAT16);
    auto* mat2 = MakeTensor(executor, {0, 32}, op::DataType::DT_FLOAT16);
    auto* out = mmv3u::ProcessEmptyTensorWithTrans(self, mat2, 1, 0, executor);
    ASSERT_NE(out, nullptr);
}

TEST_F(MatmulUtilL0Test, ProcessEmptyTensorWithTrans_Fill_TransMat2)
{
    auto* executor = Exec();
    auto* self = MakeTensor(executor, {16, 0}, op::DataType::DT_FLOAT16);
    auto* mat2 = MakeTensor(executor, {32, 0}, op::DataType::DT_FLOAT16);
    auto* out = mmv3u::ProcessEmptyTensorWithTrans(self, mat2, 0, 1, executor);
    ASSERT_NE(out, nullptr);
}

TEST_F(MatmulUtilL0Test, ProcessEmptyTensorWithTrans_Fill_TransBoth)
{
    auto* executor = Exec();
    auto* self = MakeTensor(executor, {0, 16}, op::DataType::DT_FLOAT16);
    auto* mat2 = MakeTensor(executor, {32, 0}, op::DataType::DT_FLOAT16);
    auto* out = mmv3u::ProcessEmptyTensorWithTrans(self, mat2, 1, 1, executor);
    ASSERT_NE(out, nullptr);
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_ScSplitKTrue)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910B);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {16, 9216}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {9216, 9344}, op::DataType::DT_FLOAT16);
    auto info = MakeInfo(16, 9216, 9344);
    EXPECT_TRUE(mmv3u::CheckAscendCScenario2(x1, x2, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_ArchNotDav2002)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND950);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto info = MakeInfo(2048, 2048, 2048);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1, x2, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_DtypeNotFp16)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND310P);
    auto* executor = Exec();
    auto info = MakeInfo(2048, 2048, 2048);
    auto* x1a = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT);
    auto* x2a = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1a, x2a, info, false, false));
    auto* x1b = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto* x2b = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1b, x2b, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_SelfFormatNotNd)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND310P);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto info = MakeInfo(2048, 2048, 2048);
    info.support_info.self_format = op::Format::FORMAT_FRACTAL_NZ;
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1, x2, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_Mat2FormatNotNz)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND310P);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto info = MakeInfo(2048, 2048, 2048);
    info.support_info.mat2_format = op::Format::FORMAT_ND;
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1, x2, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_OutputFormatNotNd)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND310P);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto info = MakeInfo(2048, 2048, 2048);
    info.support_info.mat2_format = op::Format::FORMAT_FRACTAL_NZ;
    info.support_info.output_format = op::Format::FORMAT_FRACTAL_NZ;
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1, x2, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_ShapeOutOfRange)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND310P);
    auto* executor = Exec();
    auto info = MakeInfo(0, 0, 0);
    info.support_info.mat2_format = op::Format::FORMAT_FRACTAL_NZ;
    auto* x2 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    // m=2047 < MIN
    auto* x1a = MakeTensor(executor, {2047, 2048}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1a, x2, info, false, false));
    // k=5505 > MAX：transposeX1=true 取 [dimNum-2]，false 取 [dimNum-1]
    auto* x1b = MakeTensor(executor, {5505, 2048}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1b, x2, info, true, false));
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1b, x2, info, false, false));
    // k=2047 < MIN
    auto* x1c = MakeTensor(executor, {2048, 2047}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x1c, x2, info, false, false));
    // n=2047 < MIN：transposeX2=true 取 [dimNum-2]
    auto* x2a = MakeTensor(executor, {2047, 2048}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x2, x2a, info, false, true));
    // n=5505 > MAX：transposeX2=false 取 [dimNum-1]
    auto* x2b = MakeTensor(executor, {2048, 5505}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3u::CheckAscendCScenario2(x2, x2b, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckAscendCScenario2_True)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND310P);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {2048, 2048}, op::DataType::DT_FLOAT16);
    auto info = MakeInfo(2048, 2048, 2048);
    info.support_info.mat2_format = op::Format::FORMAT_FRACTAL_NZ;
    EXPECT_TRUE(mmv3u::CheckAscendCScenario2(x1, x2, info, false, false));
}

TEST_F(MatmulUtilL0Test, CheckStreamKSKTiling_Fp32LargeK_False)
{
    auto info = MakeInfo(512, 2000001, 512, /*dtypeASize*/ 4, /*aiCoreCnt*/ 1, /*enableHf32*/ false);
    EXPECT_FALSE(mmv3u::CheckStreamKSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKSKTiling_KBelowThreshold_False)
{
    auto info = MakeInfo(512, 256, 512, /*dtypeASize*/ 2, /*aiCoreCnt*/ 1, false);
    EXPECT_FALSE(mmv3u::CheckStreamKSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKSKTiling_Fp32Align32_True)
{
    auto info = MakeInfo(32, 2048, 32, /*dtypeASize*/ 4, /*aiCoreCnt*/ 4, false);
    EXPECT_TRUE(mmv3u::CheckStreamKSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKSKTiling_MnNotEnoughCores_False)
{
    auto info = MakeInfo(256, 4096, 256, /*dtypeASize*/ 2, /*aiCoreCnt*/ 1, false);
    EXPECT_FALSE(mmv3u::CheckStreamKSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKSKTiling_Fp32Hf32Enabled)
{
    auto info = MakeInfo(32, 2048, 32, /*dtypeASize*/ 4, /*aiCoreCnt*/ 4, /*enableHf32*/ true);
    EXPECT_TRUE(mmv3u::CheckStreamKSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_MNotAligned_False)
{
    auto info = MakeInfo(768 + 1, 8192, 512, /*dtypeASize*/ 2, /*aiCoreCnt*/ 4, false);
    EXPECT_FALSE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_NNotAligned_False)
{
    auto info = MakeInfo(768, 8192, 512 + 1, /*dtypeASize*/ 2, /*aiCoreCnt*/ 4, false);
    EXPECT_FALSE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_KBelowThreshold_False)
{
    auto info = MakeInfo(768, 256, 512, /*dtypeASize*/ 2, /*aiCoreCnt*/ 4, false);
    EXPECT_FALSE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_Fp32NoHf32_False)
{
    auto info = MakeInfo(768, 8192, 512, /*dtypeASize*/ 4, /*aiCoreCnt*/ 4, false);
    EXPECT_FALSE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_TotalLessCores_False)
{
    auto info = MakeInfo(256, 8192, 256, /*dtypeASize*/ 2, /*aiCoreCnt*/ 4, false);
    EXPECT_FALSE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_TotalModZero_False)
{
    auto info = MakeInfo(512, 8192, 512, /*dtypeASize*/ 2, /*aiCoreCnt*/ 4, false);
    EXPECT_FALSE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_TotalModGtHalf_False)
{
    auto info = MakeInfo(1792, 8192, 256, /*dtypeASize*/ 2, /*aiCoreCnt*/ 4, false);
    EXPECT_FALSE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_True)
{
    auto info = MakeInfo(768, 8192, 512, /*dtypeASize*/ 2, /*aiCoreCnt*/ 4, false);
    EXPECT_TRUE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, CheckStreamKDPSKTiling_Fp32Hf32Enabled_True)
{
    auto info = MakeInfo(768, 8192, 768, /*dtypeASize*/ 4, /*aiCoreCnt*/ 4, /*enableHf32*/ true);
    EXPECT_TRUE(mmv3u::CheckStreamKDPSKTiling(info));
}

TEST_F(MatmulUtilL0Test, PrintIndex_Empty) { EXPECT_EQ(mmv3unn::PrintIndex(std::vector<int>{}), "[]"); }

TEST_F(MatmulUtilL0Test, PrintIndex_Single) { EXPECT_EQ(mmv3unn::PrintIndex(std::vector<int>{7}), "[7]"); }

TEST_F(MatmulUtilL0Test, PrintIndex_Multi) { EXPECT_EQ(mmv3unn::PrintIndex(std::vector<int>{2, 0, 1}), "[2,0,1]"); }

TEST_F(MatmulUtilL0Test, CheckTransposeNonContiguousStridePattern_InvalidIndex_HitPrintIndex)
{
    bool isNeedSwap = false;
    EXPECT_FALSE(
        mmv3unn::CheckTransposeNonContiguousStridePattern(op::Shape({2, 4, 3}), op::Strides({12, 1, 4}), isNeedSwap));
    EXPECT_FALSE(isNeedSwap);
}

TEST_F(MatmulUtilL0Test, CheckTransposeNonContiguousStridePattern_NeedSwap_True)
{
    bool isNeedSwap = false;
    EXPECT_TRUE(
        mmv3unn::CheckTransposeNonContiguousStridePattern(op::Shape({2, 3, 4}), op::Strides({3, 1, 6}), isNeedSwap));
    EXPECT_TRUE(isNeedSwap);
}

TEST_F(MatmulUtilL0Test, CheckTransposeNonContiguousStridePattern_NoNeedSwap_True)
{
    bool isNeedSwap = false;
    EXPECT_TRUE(
        mmv3unn::CheckTransposeNonContiguousStridePattern(op::Shape({2, 3, 4}), op::Strides({4, 8, 1}), isNeedSwap));
    EXPECT_FALSE(isNeedSwap);
}

TEST_F(MatmulUtilL0Test, CheckTransposeNonContiguousStridePattern_ZeroStride_False)
{
    bool isNeedSwap = false;
    EXPECT_FALSE(
        mmv3unn::CheckTransposeNonContiguousStridePattern(op::Shape({2, 3, 4}), op::Strides({0, 3, 1}), isNeedSwap));
}

TEST_F(MatmulUtilL0Test, CheckTransposeNonContiguousStridePattern_ShapeOne_False)
{
    bool isNeedSwap = false;
    EXPECT_FALSE(
        mmv3unn::CheckTransposeNonContiguousStridePattern(op::Shape({2, 1, 4}), op::Strides({8, 1, 4}), isNeedSwap));
}

TEST_F(MatmulUtilL0Test, CheckTransposeNonContiguousStridePattern_NotTranspose_False)
{
    bool isNeedSwap = false;
    EXPECT_FALSE(
        mmv3unn::CheckTransposeNonContiguousStridePattern(op::Shape({2, 3, 4}), op::Strides({12, 4, 1}), isNeedSwap));
}

TEST_F(MatmulUtilL0Test, CheckTransposeNonContiguousStridePattern_NonContiguous_False)
{
    bool isNeedSwap = false;
    EXPECT_FALSE(
        mmv3unn::CheckTransposeNonContiguousStridePattern(op::Shape({2, 3, 4}), op::Strides({1, 4, 8}), isNeedSwap));
}

TEST_F(MatmulUtilL0Test, MultiMulTranspose_ANotTrans_BTrans_True)
{
    auto* executor = Exec();
    const aclTensor* self = MakeTensor(executor, {16, 32}, op::DataType::DT_FLOAT);
    const aclTensor* mat2 = Make2DView(executor, op::DataType::DT_FLOAT, op::Shape({32, 16}), op::Shape({16, 32}),
                                       op::Strides({1, 16}));
    bool transposeX2 = false;
    EXPECT_TRUE(mmv3unn::MultiMulTranspose(self, mat2, transposeX2, executor));
    EXPECT_FALSE(transposeX2);
}

TEST_F(MatmulUtilL0Test, MultiMulTranspose_ATrans_BNotTrans_TransposeX2)
{
    auto* executor = Exec();
    const aclTensor* self = Make2DView(executor, op::DataType::DT_FLOAT, op::Shape({16, 32}), op::Shape({32, 16}),
                                       op::Strides({1, 32}));
    const aclTensor* mat2 = MakeTensor(executor, {32, 16}, op::DataType::DT_FLOAT);
    bool transposeX2 = false;
    EXPECT_TRUE(mmv3unn::MultiMulTranspose(self, mat2, transposeX2, executor));
    EXPECT_TRUE(transposeX2);
}

TEST_F(MatmulUtilL0Test, MultiMulTranspose_ATrans_BTrans_True)
{
    auto* executor = Exec();
    const aclTensor* self = Make2DView(executor, op::DataType::DT_FLOAT, op::Shape({16, 32}), op::Shape({32, 16}),
                                       op::Strides({1, 32}));
    const aclTensor* mat2 = Make2DView(executor, op::DataType::DT_FLOAT, op::Shape({32, 16}), op::Shape({16, 32}),
                                       op::Strides({1, 16}));
    bool transposeX2 = false;
    EXPECT_TRUE(mmv3unn::MultiMulTranspose(self, mat2, transposeX2, executor));
    EXPECT_FALSE(transposeX2);
}

TEST_F(MatmulUtilL0Test, MultiMulTranspose_NoTransBoth_TransposeX2)
{
    auto* executor = Exec();
    const aclTensor* self = MakeTensor(executor, {16, 32}, op::DataType::DT_FLOAT);
    const aclTensor* mat2 = MakeTensor(executor, {32, 16}, op::DataType::DT_FLOAT);
    bool transposeX2 = false;
    EXPECT_TRUE(mmv3unn::MultiMulTranspose(self, mat2, transposeX2, executor));
    EXPECT_TRUE(transposeX2);
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_NullAndGuard)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910B);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(static_cast<const aclTensor*>(nullptr), x2, info, kAllowFp32Down));
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, static_cast<const aclTensor*>(nullptr), info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_Empty_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910B);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {0, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_NzFormat_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910B);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_UnsupportedArch_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_Dav2201DtypeMismatch_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910B);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_BF16);
    MmOpInfo info{};
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_Success_CheckShapeSupport)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND950);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_TRUE(mmv3unn::CheckGemmV3Support(x1, x2, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_Dav2201Bf16_Success)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910B);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_BF16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_BF16);
    MmOpInfo info{};
    EXPECT_TRUE(mmv3unn::CheckGemmV3Support(x1, x2, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support4_SecondOperands_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND950);
    auto* executor = Exec();
    MmOpInfo info{};
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2a = MakeTensor(executor, {512, 0}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2a, info, kAllowFp32Down));
    auto* x2b = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2b, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support6_Success_CheckShapeSupport)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND950);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* bias = MakeTensor(executor, {512}, op::DataType::DT_FLOAT16);
    auto* out = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_TRUE(mmv3unn::CheckGemmV3Support(x1, x2, bias, out, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support6_EmptyAndNz_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND950);
    auto* executor = Exec();
    auto* out = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    auto* x1a = MakeTensor(executor, {0, 512}, op::DataType::DT_FLOAT16);
    auto* x2a = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1a, x2a, nullptr, out, info, kAllowFp32Down));
    auto* x1b = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    auto* x2b = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1b, x2b, nullptr, out, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support6_UnsupportedArch_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* out = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2, nullptr, out, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support6_Dav2201DtypeMismatch_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND910B);
    auto* executor = Exec();
    auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_BF16);
    auto* out = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2, nullptr, out, info, kAllowFp32Down));
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support6_Dav2201Bf16AndSecondOperands)
{
    auto* executor = Exec();
    auto* out = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    MmOpInfo info{};
    {
        op::SocVersionManager guard(op::SocVersion::ASCEND910B);
        auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_BF16);
        auto* x2 = MakeTensor(executor, {512, 512}, op::DataType::DT_BF16);
        EXPECT_TRUE(mmv3unn::CheckGemmV3Support(x1, x2, nullptr, out, info, kAllowFp32Down));
    }
    {
        op::SocVersionManager guard(op::SocVersion::ASCEND950);
        auto* x1 = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
        auto* x2e = MakeTensor(executor, {512, 0}, op::DataType::DT_FLOAT16);
        EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2e, nullptr, out, info, kAllowFp32Down));
        auto* x2n = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
        EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1, x2n, nullptr, out, info, kAllowFp32Down));
    }
}

TEST_F(MatmulUtilL0Test, CheckGemmV3Support_GuardBranches_False)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND950);
    auto* executor = Exec();
    MmOpInfo info{};
    // CheckShapeValid 失败：3D 输入
    auto* x1a = MakeTensor(executor, {2, 512, 512}, op::DataType::DT_FLOAT16);
    auto* x2a = MakeTensor(executor, {2, 512, 512}, op::DataType::DT_FLOAT16);
    auto* outa = MakeTensor(executor, {2, 512, 512}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1a, x2a, info, kAllowFp32Down));
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1a, x2a, nullptr, outa, info, kAllowFp32Down));
    // CheckDtypeValid 失败：int8 输入
    auto* x1b = MakeTensor(executor, {512, 512}, op::DataType::DT_INT8);
    auto* x2b = MakeTensor(executor, {512, 512}, op::DataType::DT_INT8);
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1b, x2b, info, kAllowFp32Down));
    // CheckMathType 失败：非法 cubeMathType
    auto* x1c = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    auto* x2c = MakeTensor(executor, {512, 512}, op::DataType::DT_FLOAT16);
    EXPECT_FALSE(mmv3unn::CheckGemmV3Support(x1c, x2c, info, static_cast<int8_t>(99)));
}

TEST_F(MatmulUtilL0Test, Dav2201_UpdateOutputDtype)
{
    mmv3unn::Dav2201MatMulRule rule(NpuArch::DAV_2201);
    EXPECT_EQ(rule.UpdateOutputDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, kAllowFp32Down),
              op::DataType::DT_FLOAT);
    EXPECT_EQ(rule.UpdateOutputDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, kUseFp16),
              op::DataType::DT_FLOAT16);
    EXPECT_EQ(rule.UpdateOutputDtype(op::DataType::DT_BF16, op::DataType::DT_BF16, kKeepDtype), op::DataType::DT_BF16);
    mmv3unn::Dav2201MatMulRule rule3510(NpuArch::DAV_3510);
    EXPECT_EQ(rule3510.UpdateOutputDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, kAllowFp32Down),
              op::DataType::DT_FLOAT16);
}

TEST_F(MatmulUtilL0Test, Dav2201_UpdateBiasDtype)
{
    mmv3unn::Dav2201MatMulRule rule(NpuArch::DAV_2201);
    EXPECT_EQ(rule.UpdateBiasDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT), op::DataType::DT_FLOAT);
    EXPECT_EQ(rule.UpdateBiasDtype(op::DataType::DT_FLOAT16, op::DataType::DT_BF16), op::DataType::DT_FLOAT);
    EXPECT_EQ(rule.UpdateBiasDtype(op::DataType::DT_BF16, op::DataType::DT_BF16), op::DataType::DT_FLOAT);
    EXPECT_EQ(rule.UpdateBiasDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT16);
    mmv3unn::Dav2201MatMulRule rule3510(NpuArch::DAV_3510);
    EXPECT_EQ(rule3510.UpdateBiasDtype(op::DataType::DT_BF16, op::DataType::DT_BF16), op::DataType::DT_BF16);
}

TEST_F(MatmulUtilL0Test, Default_UpdateOutputDtype)
{
    mmv3unn::DefaultMatMulRule rule(NpuArch::DAV_1001);
    EXPECT_EQ(rule.UpdateOutputDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT), op::DataType::DT_FLOAT);
    EXPECT_EQ(rule.UpdateOutputDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT16);
}

TEST_F(MatmulUtilL0Test, Default_PromoteOutputAndBiasDtype)
{
    mmv3unn::DefaultMatMulRule rule(NpuArch::DAV_1001);
    EXPECT_EQ(rule.PromoteOutputAndBiasDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT), op::DataType::DT_FLOAT);
    EXPECT_EQ(rule.PromoteOutputAndBiasDtype(op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT);
    EXPECT_EQ(rule.PromoteOutputAndBiasDtype(op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT16),
              op::DataType::DT_FLOAT16);
}

TEST_F(MatmulUtilL0Test, BuildRule_SelectByArch)
{
    {
        op::SocVersionManager guard(op::SocVersion::ASCEND910B);
        auto rule = mmv3unn::BuildRule();
        ASSERT_NE(rule, nullptr);
        EXPECT_GT(rule->GetSupportedDTypes().size(), 0U);
    }
    {
        op::SocVersionManager guard(op::SocVersion::ASCEND910);
        auto rule = mmv3unn::BuildRule();
        ASSERT_NE(rule, nullptr);
        EXPECT_GT(rule->GetSupportedDTypes().size(), 0U);
    }
}

class l2_matmul_util_entry_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_matmul_util_entry_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_matmul_util_entry_test TearDown" << endl; }
};

TEST_F(l2_matmul_util_entry_test, aclnn_matmul_fp32_multi_mul_3510)
{
    op::SocVersionManager guard(op::SocVersion::ASCEND950);
    auto a_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto b_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_desc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    auto ut = OP_API_UT(aclnnMatmul, INPUT(a_desc, b_desc), OUTPUT(out_desc), kUseFp32Add);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_util_entry_test, aclnn_matmul_fp16)
{
    auto a_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto b_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnMatmul, INPUT(a_desc, b_desc), OUTPUT(out_desc), kAllowFp32Down);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_matmul_util_entry_test, aclnn_addmm_fp32)
{
    auto self = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto mat1 = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto mat2 = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto beta = ScalarDesc(1.0f);
    auto alpha = ScalarDesc(1.0f);
    auto ut = OP_API_UT(aclnnAddmm, INPUT(self, mat1, mat2, beta, alpha), OUTPUT(out), kAllowFp32Down);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

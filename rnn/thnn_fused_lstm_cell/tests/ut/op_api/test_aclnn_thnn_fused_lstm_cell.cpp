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

#include "opdev/op_log.h"
#include "../../../op_api/aclnn_thnn_fused_lstm_cell.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_thnn_fused_lstm_cell_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_thnn_fused_lstm_cell_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_thnn_fused_lstm_cell_test TearDown" << std::endl; }
};

// 正常input场景
TEST_F(l2_thnn_fused_lstm_cell_test, ascend910B2_normal_float)
{
    int64_t B = 3;
    int64_t H = 5;
    vector<int64_t> common_shape = {B, H};
    vector<int64_t> bias_shape = {4 * H};
    vector<int64_t> gates_shape = {B, 4 * H};

    auto inputGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cx = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto inputBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto storage = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThnnFusedLstmCell, INPUT(inputGates, hiddenGates, cx, inputBias, hiddenBias),
                        OUTPUT(hy, cy, storage));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 负向用例:inputGates 为空指针,由 EZ1011 入口上报,返回 ACLNN_ERR_PARAM_NULLPTR
TEST_F(l2_thnn_fused_lstm_cell_test, ascend910B2_input_gates_nullptr)
{
    int64_t B = 3;
    int64_t H = 5;
    vector<int64_t> common_shape = {B, H};
    vector<int64_t> bias_shape = {4 * H};
    vector<int64_t> gates_shape = {B, 4 * H};

    auto hiddenGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cx = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto inputBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto storage = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThnnFusedLstmCell, INPUT(nullptr, hiddenGates, cx, inputBias, hiddenBias),
                        OUTPUT(hy, cy, storage));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 负向用例:inputBias 与 hiddenBias 需成对传入,单独缺失 hiddenBias 时由 EZ1011 入口上报
TEST_F(l2_thnn_fused_lstm_cell_test, ascend910B2_bias_pair_invalid)
{
    int64_t B = 3;
    int64_t H = 5;
    vector<int64_t> common_shape = {B, H};
    vector<int64_t> bias_shape = {4 * H};
    vector<int64_t> gates_shape = {B, 4 * H};

    auto inputGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cx = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto inputBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto storage = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThnnFusedLstmCell, INPUT(inputGates, hiddenGates, cx, inputBias, nullptr),
                        OUTPUT(hy, cy, storage));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 负向用例:inputGates 为 1 维,由 EZ0011 入口上报,返回 ACLNN_ERR_PARAM_INVALID
TEST_F(l2_thnn_fused_lstm_cell_test, ascend910B2_input_gates_dim_invalid)
{
    int64_t B = 3;
    int64_t H = 5;
    vector<int64_t> common_shape = {B, H};
    vector<int64_t> bias_shape = {4 * H};
    vector<int64_t> gates_shape = {B, 4 * H};
    vector<int64_t> bad_gates_shape = {B * 4 * H}; // 期望 2 维

    auto inputGates = TensorDesc(bad_gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cx = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto inputBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto storage = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThnnFusedLstmCell, INPUT(inputGates, hiddenGates, cx, inputBias, hiddenBias),
                        OUTPUT(hy, cy, storage));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向用例:inputGates 末维不等于 4*hiddenSize,由 EZ0009 入口上报,返回 ACLNN_ERR_PARAM_INVALID
TEST_F(l2_thnn_fused_lstm_cell_test, ascend910B2_input_gates_shape_invalid)
{
    int64_t B = 3;
    int64_t H = 5;
    vector<int64_t> common_shape = {B, H};
    vector<int64_t> bias_shape = {4 * H};
    vector<int64_t> gates_shape = {B, 4 * H};
    vector<int64_t> bad_gates_shape = {B, 4 * H + 1}; // 末维与 4*hiddenSize 不符

    auto inputGates = TensorDesc(bad_gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cx = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto inputBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto storage = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThnnFusedLstmCell, INPUT(inputGates, hiddenGates, cx, inputBias, hiddenBias),
                        OUTPUT(hy, cy, storage));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向用例:inputGates dtype 不在支持列表内,由 EZ0019 入口上报,返回 ACLNN_ERR_PARAM_INVALID
TEST_F(l2_thnn_fused_lstm_cell_test, ascend910B2_input_gates_dtype_invalid)
{
    int64_t B = 3;
    int64_t H = 5;
    vector<int64_t> common_shape = {B, H};
    vector<int64_t> bias_shape = {4 * H};
    vector<int64_t> gates_shape = {B, 4 * H};

    auto inputGates = TensorDesc(gates_shape, ACL_INT32, ACL_FORMAT_ND); // 仅支持 FLOAT/FLOAT16
    auto hiddenGates = TensorDesc(gates_shape, ACL_INT32, ACL_FORMAT_ND);
    auto cx = TensorDesc(common_shape, ACL_INT32, ACL_FORMAT_ND);
    auto inputBias = TensorDesc(bias_shape, ACL_INT32, ACL_FORMAT_ND);
    auto hiddenBias = TensorDesc(bias_shape, ACL_INT32, ACL_FORMAT_ND);
    auto hy = TensorDesc(common_shape, ACL_INT32, ACL_FORMAT_ND);
    auto cy = TensorDesc(common_shape, ACL_INT32, ACL_FORMAT_ND);
    auto storage = TensorDesc(gates_shape, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThnnFusedLstmCell, INPUT(inputGates, hiddenGates, cx, inputBias, hiddenBias),
                        OUTPUT(hy, cy, storage));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 负向用例:hiddenGates dtype 与 inputGates 不一致,由 EZ0020 入口上报,返回 ACLNN_ERR_PARAM_INVALID
TEST_F(l2_thnn_fused_lstm_cell_test, ascend910B2_hidden_gates_dtype_mismatch)
{
    int64_t B = 3;
    int64_t H = 5;
    vector<int64_t> common_shape = {B, H};
    vector<int64_t> bias_shape = {4 * H};
    vector<int64_t> gates_shape = {B, 4 * H};

    auto inputGates = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenGates = TensorDesc(gates_shape, ACL_FLOAT16, ACL_FORMAT_ND); // 与 inputGates 不一致
    auto cx = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto inputBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hiddenBias = TensorDesc(bias_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto hy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto cy = TensorDesc(common_shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto storage = TensorDesc(gates_shape, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnThnnFusedLstmCell, INPUT(inputGates, hiddenGates, cx, inputBias, hiddenBias),
                        OUTPUT(hy, cy, storage));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

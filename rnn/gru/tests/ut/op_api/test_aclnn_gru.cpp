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
 * \file test_aclnn_gru.cpp
 * \brief
 */
#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "opdev/op_log.h"
#include "../../../op_host/op_api/aclnn_gru.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class L2GruTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "L2GruTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "L2GruTest TearDown" << std::endl;
    }
};

// 正例：单层单向FP16推理模式，无bias无hx
TEST_F(L2GruTest, ascend910b_single_layer_unidirection_fp16_inference)
{
    int64_t T = 3;
    int64_t B = 2;
    int64_t I = 8;
    int64_t H = 4;
    int64_t L = 1;
    bool hasBias = false;
    bool train = false;
    bool bidirection = false;
    bool batchFirst = false;
    double dropout = 0.0;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto wi = TensorDesc({3 * H, I}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto wh = TensorDesc({3 * H, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    vector<TensorDesc> paramsVec = {wi, wh};
    auto params = TensorListDesc(paramsVec);

    auto hx = TensorDesc({L, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto batchSizes = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);  // nullptr in actual use

    auto output = TensorDesc({T, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto hy = TensorDesc({L, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);

    // Gate outputs: 1 layer * 1 direction = 1 tensor each
    auto gateTensor = TensorDesc({T, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto rOut = TensorListDesc(1, gateTensor);
    auto zOut = TensorListDesc(1, gateTensor);
    auto nOut = TensorListDesc(1, gateTensor);
    auto hnOut = TensorListDesc(1, gateTensor);
    auto hOut = TensorListDesc(1, gateTensor);

    auto ut = OP_API_UT(
        aclnnGRU,
        INPUT(input, params, hx, batchSizes),
        OUTPUT(output, hy, rOut, zOut, nOut, hnOut, hOut),
        hasBias, L, dropout, train, bidirection, batchFirst);

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// 正例：单层单向FP16训练模式，带bias和hx
TEST_F(L2GruTest, ascend910b_single_layer_unidirection_fp16_training)
{
    int64_t T = 2;
    int64_t B = 4;
    int64_t I = 16;
    int64_t H = 8;
    int64_t L = 1;
    bool hasBias = true;
    bool train = true;
    bool bidirection = false;
    bool batchFirst = false;
    double dropout = 0.0;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto wi = TensorDesc({3 * H, I}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto wh = TensorDesc({3 * H, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto bi = TensorDesc({3 * H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto bh = TensorDesc({3 * H}, ACL_FLOAT16, ACL_FORMAT_ND);
    vector<TensorDesc> paramsVec = {wi, wh, bi, bh};
    auto params = TensorListDesc(paramsVec);

    auto hx = TensorDesc({L, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto batchSizes = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);

    auto output = TensorDesc({T, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto hy = TensorDesc({L, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto gateTensor = TensorDesc({T, B, H}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto rOut = TensorListDesc(1, gateTensor);
    auto zOut = TensorListDesc(1, gateTensor);
    auto nOut = TensorListDesc(1, gateTensor);
    auto hnOut = TensorListDesc(1, gateTensor);
    auto hOut = TensorListDesc(1, gateTensor);

    auto ut = OP_API_UT(
        aclnnGRU,
        INPUT(input, params, hx, batchSizes),
        OUTPUT(output, hy, rOut, zOut, nOut, hnOut, hOut),
        hasBias, L, dropout, train, bidirection, batchFirst);

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// 正例：单层单向FP32推理模式
TEST_F(L2GruTest, ascend910b_single_layer_unidirection_fp32_inference)
{
    int64_t T = 4;
    int64_t B = 2;
    int64_t I = 32;
    int64_t H = 16;
    int64_t L = 1;
    bool hasBias = false;
    bool train = false;
    bool bidirection = false;
    bool batchFirst = false;
    double dropout = 0.0;

    auto input = TensorDesc({T, B, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wi = TensorDesc({3 * H, I}, ACL_FLOAT, ACL_FORMAT_ND);
    auto wh = TensorDesc({3 * H, H}, ACL_FLOAT, ACL_FORMAT_ND);
    vector<TensorDesc> paramsVec = {wi, wh};
    auto params = TensorListDesc(paramsVec);

    auto hx = TensorDesc({L, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto batchSizes = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);

    auto output = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto hy = TensorDesc({L, B, H}, ACL_FLOAT, ACL_FORMAT_ND);

    auto gateTensor = TensorDesc({T, B, H}, ACL_FLOAT, ACL_FORMAT_ND);
    auto rOut = TensorListDesc(1, gateTensor);
    auto zOut = TensorListDesc(1, gateTensor);
    auto nOut = TensorListDesc(1, gateTensor);
    auto hnOut = TensorListDesc(1, gateTensor);
    auto hOut = TensorListDesc(1, gateTensor);

    auto ut = OP_API_UT(
        aclnnGRU,
        INPUT(input, params, hx, batchSizes),
        OUTPUT(output, hy, rOut, zOut, nOut, hnOut, hOut),
        hasBias, L, dropout, train, bidirection, batchFirst);

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
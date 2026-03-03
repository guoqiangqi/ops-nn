/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "l1_loss_grad_tiling.h"
#include "../../../op_kernel/l1_loss_grad_tiling_data.h"
#include "../../../op_kernel/l1_loss_grad_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class L1LossGradTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "L1LossGradTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "L1LossGradTiling TearDown " << endl;
    }
};

TEST_F(L1LossGradTiling, ascend910b_test_tiling_fp16_001)
{
    optiling::L1LossGradCompileInfo compileInfo = {64, 196608, true};
    gert::TilingContextPara tilingContextPara(
        "L1LossGrad",
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // grads
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // predict
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // label
        },
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // y
        },
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "128 144 1 1 144 128 144 0 956301312 1 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(L1LossGradTiling, ascend910b_test_tiling_bf16_002)
{
    optiling::L1LossGradCompileInfo compileInfo = {64, 196608, true};
    gert::TilingContextPara tilingContextPara(
        "L1LossGrad",
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_BF16, ge::FORMAT_ND}, // grads
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_BF16, ge::FORMAT_ND}, // predict
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_BF16, ge::FORMAT_ND}, // label
        },
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_BF16, ge::FORMAT_ND}, // y
        },
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "128 144 1 1 144 128 144 0 956301312 2 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(L1LossGradTiling, ascend910b_test_tiling_fp32_003)
{
    optiling::L1LossGradCompileInfo compileInfo = {64, 196608, true};
    gert::TilingContextPara tilingContextPara(
        "L1LossGrad",
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND}, // grads
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND}, // predict
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND}, // label
        },
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND}, // y
        },
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "128 136 1 1 136 128 136 0 956301312 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
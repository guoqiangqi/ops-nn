/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "l2_loss_tiling.h"
#include "../../../op_kernel/l2_loss_tiling_data.h"
#include "../../../op_kernel/l2_loss_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class L2LossTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "L2LossTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "L2LossTiling TearDown " << endl;
    }
};

TEST_F(L2LossTiling, ascend910b_test_tiling_fp32_001)
{
    optiling::L2LossCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "L2Loss",
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {33554432};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(L2LossTiling, ascend910b_test_tiling_fp16_002)
{
    optiling::L2LossCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "L2Loss",
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {33554432};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(L2LossTiling, ascend910b_test_tiling_bf16_003)
{
    optiling::L2LossCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "L2Loss",
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {33554432};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

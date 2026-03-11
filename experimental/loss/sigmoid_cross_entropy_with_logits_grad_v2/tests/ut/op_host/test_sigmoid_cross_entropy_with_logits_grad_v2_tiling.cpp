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
#include "sigmoid_cross_entropy_with_logits_grad_v2_tiling.h"
#include "../../../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"
#include "../../../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class SigmoidCEGradV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SigmoidCEGradV2Tiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "SigmoidCEGradV2Tiling TearDown" << endl;
    }
};

TEST_F(SigmoidCEGradV2Tiling, ascend910b_test_tiling_fp32_basic)
{
    optiling::SigmoidGradV2CompileInfo compileInfo = {64, 262144, false};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"reduction", Ops::Math::AnyValue::CreateFrom<std::string>("none")}
    };
    gert::TilingContextPara tilingContextPara(
        "SigmoidCrossEntropyWithLogitsGradV2",
        {
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs,
        &compileInfo);
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCaseForEle(tilingContextPara, ge::GRAPH_SUCCESS, false, expectTilingKey, false,
        EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(SigmoidCEGradV2Tiling, ascend910b_test_tiling_fp32_weight_pos)
{
    optiling::SigmoidGradV2CompileInfo compileInfo = {64, 262144, false};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"reduction", Ops::Math::AnyValue::CreateFrom<std::string>("mean")}
    };
    gert::TilingContextPara tilingContextPara(
        "SigmoidCrossEntropyWithLogitsGradV2",
        {
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs,
        &compileInfo);
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCaseForEle(tilingContextPara, ge::GRAPH_SUCCESS, false, expectTilingKey, false,
        EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

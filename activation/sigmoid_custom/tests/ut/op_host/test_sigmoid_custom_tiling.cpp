/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

class SigmoidCustomTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SigmoidCustomTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SigmoidCustomTilingTest TearDown" << std::endl;
    }
};

TEST_F(SigmoidCustomTilingTest, sigmoid_custom_tiling_fp32)
{
    struct SigmoidCustomCompileInfo {} compileInfo;

    gert::TilingContextPara tilingContextPara(
        "SigmoidCustom",
        {
            {{{8, 2048}, {8, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 2048}, {8, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo,
        64,
        262144);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "16384 16384 16384 1 1 16384 16384 0 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SigmoidCustomTilingTest, sigmoid_custom_tiling_fp16)
{
    struct SigmoidCustomCompileInfo {} compileInfo;

    gert::TilingContextPara tilingContextPara(
        "SigmoidCustom",
        {
            {{{8, 2048}, {8, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{8, 2048}, {8, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {},
        &compileInfo,
        64,
        262144);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "16384 32768 32768 1 1 32768 32768 0 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SigmoidCustomTilingTest, sigmoid_custom_tiling_bf16)
{
    struct SigmoidCustomCompileInfo {} compileInfo;

    gert::TilingContextPara tilingContextPara(
        "SigmoidCustom",
        {
            {{{8, 2048}, {8, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{8, 2048}, {8, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {},
        &compileInfo,
        64,
        262144);
    uint64_t expectTilingKey = 2;
    string expectTilingData = "16384 32768 32768 1 1 32768 32768 0 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

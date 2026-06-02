/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <iostream>
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class LayerNormalizationGradTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "LayerNormalizationGradTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "LayerNormalizationGradTiling TearDown" << std::endl;
    }
};

TEST_F(LayerNormalizationGradTiling, layer_normalization_grad_float32_success)
{
    struct LayerNormalizationGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LayerNormalizationGrad",
        {
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},    // dy
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},    // x
            {{{64, 2}, {64, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // gamma
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},                   // mean
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},                   // rstd
        },
        {
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},    // dx
            {{{64, 2}, {64, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // dgamma
            {{{64, 2}, {64, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // dbeta
        },
        {
            /* attrs: 无 */
        },
        &compileInfo,
        64, 
        262144,
        4096);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "16 16 16 1 0 16 2 0 16 16 1 16 1 ";
    std::vector<size_t> expectWorkspaces = {16779264}; 
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(LayerNormalizationGradTiling, layer_normalization_grad_float16_success)
{
    struct LayerNormalizationGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LayerNormalizationGrad",
        {
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64, 2}, {64, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64, 2}, {64, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64, 2}, {64, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            /* attrs */
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "16 16 16 1 7 9 4294967298 0 16 16 1 16 2 ";
    std::vector<size_t> expectWorkspaces = {16778368}; 
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(LayerNormalizationGradTiling, layer_normalization_grad_bfloat16_success)
{
    struct LayerNormalizationGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LayerNormalizationGrad",
        {
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{64, 2}, {64, 2}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{16, 16, 64, 2}, {16, 16, 64, 2}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{64, 2}, {64, 2}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{64, 2}, {64, 2}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            /* attrs */
        },
        &compileInfo);
    uint64_t expectTilingKey = 2;
    string expectTilingData = "16 16 16 1 7 9 4294967298 0 16 16 1 16 2 ";
    std::vector<size_t> expectWorkspaces = {16778368}; 
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

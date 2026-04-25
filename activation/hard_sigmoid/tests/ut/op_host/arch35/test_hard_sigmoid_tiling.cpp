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
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_kernel/arch35/hard_sigmoid_tiling_data.h"

using namespace std;
using namespace ge;

class HardSigmoidTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "HardSigmoidTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "HardSigmoidTiling TearDown" << std::endl;
    }
};

std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};

TEST_F(HardSigmoidTiling, hard_sigmoid_float32)
{
    struct HardSigmoidCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "HardSigmoid",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // input tensor
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output tensor
        },
        {
            /* attrs */
        },
        &compileInfo,
        64,     // number of cores obtained in the tiling phase
        262144, // the ubsize obtained in the tiling phase
        4096);  // specifies the maximum size of the tiling data
    uint64_t expectTilingKey = 0;  // HARDSIGMOID_TPL_SCH_MODE_0 = float32
    string expectTilingData = "64 2048 32 32 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(HardSigmoidTiling, hard_sigmoid_float16)
{
    struct HardSigmoidCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "HardSigmoid",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // input tensor
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // output tensor
        },
        {
            /* attrs */
        },
        &compileInfo,
        64,
        262144,
        4096);
    uint64_t expectTilingKey = 1;  // HARDSIGMOID_TPL_SCH_MODE_1 = float16
    string expectTilingData = "64 2048 32 32 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(HardSigmoidTiling, hard_sigmoid_int32)
{
    struct HardSigmoidCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "HardSigmoid",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND}, // input tensor
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output tensor (int32->float32)
        },
        {
            /* attrs */
        },
        &compileInfo,
        64,
        262144,
        4096);
    uint64_t expectTilingKey = 2;  // HARDSIGMOID_TPL_SCH_MODE_2 = int32
    string expectTilingData = "64 2048 32 32 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(HardSigmoidTiling, hard_sigmoid_bf16)
{
    struct HardSigmoidCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "HardSigmoid",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND}, // input tensor
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND}, // output tensor
        },
        {
            /* attrs */
        },
        &compileInfo,
        64,
        262144,
        4096);
    uint64_t expectTilingKey = 3;  // HARDSIGMOID_TPL_SCH_MODE_3 = bf16
    string expectTilingData = "64 2048 32 32 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

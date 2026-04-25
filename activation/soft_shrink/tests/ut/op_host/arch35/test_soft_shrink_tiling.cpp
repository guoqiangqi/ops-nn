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
#include "any_value.h"
#include "../../../../op_kernel/arch35/soft_shrink_tiling_data.h"

using namespace std;
using namespace ge;

class SoftShrinkTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftShrinkTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SoftShrinkTiling TearDown" << std::endl;
    }
};

std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};

TEST_F(SoftShrinkTiling, soft_shrink_float32)
{
    struct SoftShrinkCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftShrink",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // input tensor
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output tensor
        },
        {
            gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(0.5f)),
        },
        &compileInfo,
        64,     // number of cores obtained in the tiling phase
        262144, // the ubsize obtained in the tiling phase, but the actual obtained value is 256 bytes less than the
                // specified value
        4096);  // specifies the maximum size of the tiling data in the tiling phase
    uint64_t expectTilingKey = 0;
    // SoftShrinkTilingData serialized as 4-byte uint32: needCoreNum(2) totalElements(2048,0) perCoreElements(1024,0) lastCoreElements(1024,0) lambd(1056964608)
    string expectTilingData = "2 2048 1024 1024 1056964608 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SoftShrinkTiling, soft_shrink_float16)
{
    struct SoftShrinkCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftShrink",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // input tensor
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // output tensor
        },
        {
            gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(0.5f)),
        },
        &compileInfo,
        64,
        262144,
        4096);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "2 2048 1024 1024 1056964608 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SoftShrinkTiling, soft_shrink_bfloat16)
{
    struct SoftShrinkCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftShrink",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND}, // input tensor
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND}, // output tensor
        },
        {
            gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(0.5f)),
        },
        &compileInfo,
        64,
        262144,
        4096);
    uint64_t expectTilingKey = 2;
    string expectTilingData = "2 2048 1024 1024 1056964608 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

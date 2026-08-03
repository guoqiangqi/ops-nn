/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

class SquaredReluTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SquaredReluTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SquaredReluTiling TearDown" << std::endl; }
};

TEST_F(SquaredReluTiling, squared_relu_float32_success)
{
    struct SquaredReluCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("SquaredRelu",
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // x
                                              },
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // y
                                              },
                                              {
                                                  /* attrs */
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "35218731835392 4294967297 35184372105200 8200 35184372088832 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SquaredReluTiling, squared_relu_float16_success)
{
    struct SquaredReluCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("SquaredRelu",
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // x
                                              },
                                              {
                                                  {{{256, 32}, {256, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // y
                                              },
                                              {
                                                  /* attrs */
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "35253091573760 4294967297 35184372121568 8208 35184372088833 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

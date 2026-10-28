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
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class AddnExamplePyptoTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "AddnExamplePyptoTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "AddnExamplePyptoTiling TearDown" << endl; }
};

struct AddnExamplePyptoCompileInfo {};

TEST_F(AddnExamplePyptoTiling, shape_ok)
{
    AddnExamplePyptoCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("AddnExamplePypto",
                                              {
                                                  {{{4, 64}, {4, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64}, {1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "4 64 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AddnExamplePyptoTiling, offsets_num_mismatch)
{
    AddnExamplePyptoCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("AddnExamplePypto",
                                              {
                                                  {{{4, 64}, {4, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64}, {1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(AddnExamplePyptoTiling, cols_unaligned)
{
    AddnExamplePyptoCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("AddnExamplePypto",
                                              {
                                                  {{{4, 63}, {4, 63}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 63}, {1, 63}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

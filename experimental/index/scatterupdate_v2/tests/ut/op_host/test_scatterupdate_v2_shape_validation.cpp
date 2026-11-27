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

#include "tiling_case_executor.h"

TEST(ScatterupdateV2ShapeValidation, rejects_index_count_mismatch)
{
    struct ScatterupdateV2CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("ScatterupdateV2",
                                              {
                                                  {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},     // input
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},       // indices
                                                  {{{1, 4}, {1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // updates
                                              },
                                              {
                                                  {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output
                                              },
                                              {
                                                  /* attrs */
                                              },
                                              &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

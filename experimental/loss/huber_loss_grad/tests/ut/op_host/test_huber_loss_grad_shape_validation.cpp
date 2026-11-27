/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "tiling_case_executor.h"

TEST(HuberLossGradShapeValidation, rejects_mismatched_input_shapes)
{
    struct HuberLossGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("HuberLossGrad",
                                              {
                                                  {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // predictions
                                                  {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}, // targets
                                              },
                                              {
                                                  {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // grad_output
                                              },
                                              {
                                                  /* attrs */
                                              },
                                              &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

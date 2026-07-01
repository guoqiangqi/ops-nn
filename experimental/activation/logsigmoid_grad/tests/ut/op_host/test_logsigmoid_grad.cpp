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

using namespace ge;

class LogsigmoidGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LogsigmoidGradTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "LogsigmoidGradTiling TearDown" << std::endl; }
};

TEST_F(LogsigmoidGradTiling, tiling_fp32_smoke)
{
    struct LogsigmoidGradCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogsigmoidGrad",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo,
        64,
        262144,
        4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS);
}

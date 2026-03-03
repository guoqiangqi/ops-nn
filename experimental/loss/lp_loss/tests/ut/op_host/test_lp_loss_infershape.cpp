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
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class LpLossInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "LpLossInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "LpLossInfershape TearDown" << std::endl;
    }
};

TEST_F(LpLossInfershape, lp_loss_infershape_test1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LpLoss",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // predict
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // label
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output y
        },
        {
            gert::InfershapeContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
            gert::InfershapeContextPara::OpAttr("reduction", Ops::Math::AnyValue::CreateFrom<std::string>("mean")),
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class SwishGradInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SwishGradInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SwishGradInfershape TearDown" << std::endl;
    }
};

TEST_F(SwishGradInfershape, swish_grad_infershape_test1)
{
    std::cout << "-------------zeng--------------" << std::endl;
    gert::InfershapeContextPara infershapeContextPara(
        "SwishGrad",
        {
            {{{3, 4}, {3, 4}, {3, 4}, {3, 4}, 1}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}, {}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SwishGradInfershape, swish_grad_infershape_test2)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SwishGrad",
        {
            {{{5, -1}, {5, -1}, {5, -1}, {5, -1}, 1}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}, {}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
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

class L1LossGradInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "L1LossGradInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "L1LossGradInfershape TearDown" << std::endl;
    }
};

TEST_F(L1LossGradInfershape, l1_loss_grad_infershape_static)
{
    // 测试静态 Shape: 输入均为 [3, 4]
    // Inputs: grads(0), predict(1), label(2)
    gert::InfershapeContextPara infershapeContextPara(
        "L1LossGrad",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // Index 0: grads
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // Index 1: predict
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // Index 2: label
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, // Output 0: y
        });
    
    // 预期输出: [3, 4]
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(L1LossGradInfershape, l1_loss_grad_infershape_dynamic)
{
    // 测试动态 Shape: 输入均为 [5, -1]
    gert::InfershapeContextPara infershapeContextPara(
        "L1LossGrad",
        {
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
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

class SigmoidCEGradV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SigmoidCEGradV2Infershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SigmoidCEGradV2Infershape TearDown" << std::endl;
    }
};

TEST_F(SigmoidCEGradV2Infershape, sigmoid_ce_grad_v2_infershape_test1)
{
    std::vector<gert::InfershapeContextPara::OpAttr> attrs = {
        {"reduction", Ops::Math::AnyValue::CreateFrom<std::string>("none")}
    };
    gert::InfershapeContextPara infershapeContextPara(
        "SigmoidCrossEntropyWithLogitsGradV2",
        {
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16, 16, 4}, {1, 16, 16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs);
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 16, 16, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SigmoidCEGradV2Infershape, sigmoid_ce_grad_v2_infershape_test2)
{
    std::vector<gert::InfershapeContextPara::OpAttr> attrs = {
        {"reduction", Ops::Math::AnyValue::CreateFrom<std::string>("mean")}
    };
    gert::InfershapeContextPara infershapeContextPara(
        "SigmoidCrossEntropyWithLogitsGradV2",
        {
            {{{2, -1, 8}, {2, -1, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, -1, 8}, {2, -1, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, -1, 8}, {2, -1, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        attrs);
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, -1, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

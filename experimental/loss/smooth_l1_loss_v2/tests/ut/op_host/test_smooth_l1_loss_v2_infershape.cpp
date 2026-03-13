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
#include "any_value.h"

class SmoothL1LossV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SmoothL1LossV2Infershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SmoothL1LossV2Infershape TearDown" << std::endl;
    }
};

TEST_F(SmoothL1LossV2Infershape, smooth_l1_loss_v2_infershape_test1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SmoothL1LossV2",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // predict
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // label
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},  // reduction="mean" -> scalar
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SmoothL1LossV2Infershape, smooth_l1_loss_v2_infershape_test2)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SmoothL1LossV2",
        {
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // predict
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // label
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},  // reduction="mean" -> scalar
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SmoothL1LossV2Infershape, smooth_l1_loss_v2_infershape_reduction_none)
{
    std::vector<gert::InfershapeContextPara::OpAttr> attrs = {
        {"reduction", Ops::Math::AnyValue::CreateFrom<std::string>("none")},
    };
    gert::InfershapeContextPara infershapeContextPara(
        "SmoothL1LossV2",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},  // predict
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},  // label
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs);
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3},  // reduction="none" -> same as input
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
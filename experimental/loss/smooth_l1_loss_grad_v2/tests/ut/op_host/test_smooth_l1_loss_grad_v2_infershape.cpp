/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ...
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "any_value.h"

using namespace Ops::Math;

class SmoothL1LossGradV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SmoothL1LossGradV2Infershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SmoothL1LossGradV2Infershape TearDown" << std::endl;
    }
};

TEST_F(SmoothL1LossGradV2Infershape, infer_shape_static_same_rank)
{
    std::vector<gert::InfershapeContextPara::OpAttr> attrs = {
        {"reduction", AnyValue::CreateFrom<std::string>("none")},
    };
    gert::InfershapeContextPara infershapeContextPara(
        "SmoothL1LossGradV2",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // predict
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // label
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // dout (同形状)
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},          // gradient
        },
        attrs);
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},  // 输出应与 predict 相同
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SmoothL1LossGradV2Infershape, infer_shape_dynamic_same_rank)
{
    std::vector<gert::InfershapeContextPara::OpAttr> attrs = {
        {"reduction", AnyValue::CreateFrom<std::string>("none")},
    };
    gert::InfershapeContextPara infershapeContextPara(
        "SmoothL1LossGradV2",
        {
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5, -1}, {5, -1}}, ge::DT_FLOAT, ge::FORMAT_ND}, // dout 同形状
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs);
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SmoothL1LossGradV2Infershape, infer_shape_dout_scalar)
{
    std::vector<gert::InfershapeContextPara::OpAttr> attrs = {
        {"reduction", AnyValue::CreateFrom<std::string>("sum")},
    };
    gert::InfershapeContextPara infershapeContextPara(
        "SmoothL1LossGradV2",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},        // 标量 dout
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs);
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
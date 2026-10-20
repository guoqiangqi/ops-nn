/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fake_quant_with_min_max_vars_per_channel_gradient_infershape.cpp
 * \brief FakeQuantWithMinMaxVarsPerChannelGradient InferShape 单元测试
 *
 * InferShape 规则（见 op_host/fake_quant_with_min_max_vars_per_channel_gradient_infershape.cpp）：
 *   backprops_wrt_x.shape   = x.shape（即 gradients.shape）；
 *   backprops_wrt_min.shape = min.shape；
 *   backprops_wrt_max.shape = max.shape（-1 动态维 / -2 unknown rank 原样透传）。
 */

#include <gtest/gtest.h>

#include "infershape_case_executor.h"

class FakeQuantWithMinMaxVarsPerChannelGradientInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsPerChannelGradientInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsPerChannelGradientInfershape TearDown" << std::endl;
    }
};

// 2D：bpx 跟随 x（[b, d]），bpmin/bpmax 跟随 min/max（[d]）
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInfershape, infershape_2d)
{
    gert::InfershapeContextPara para("FakeQuantWithMinMaxVarsPerChannelGradient",
                                     {
                                         {{{32, 128}, {32, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{32, 128}, {32, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{128}, {128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{128}, {128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{32, 128}, {128}, {128}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 4D：bpx 跟随 x（[b, h, w, d]）
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInfershape, infershape_4d)
{
    gert::InfershapeContextPara para("FakeQuantWithMinMaxVarsPerChannelGradient",
                                     {
                                         {{{2, 3, 4, 16}, {2, 3, 4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 4, 16}, {2, 3, 4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4, 16}, {16}, {16}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 动态维：-1 原样透传
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInfershape, infershape_dynamic)
{
    gert::InfershapeContextPara para("FakeQuantWithMinMaxVarsPerChannelGradient",
                                     {
                                         {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, -1, -1, 64}, {64}, {64}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 动态维：x 末维未知（-1）时同样透传（E89999 类场景的 desc 形态）
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInfershape, infershape_dynamic_last_dim_unknown)
{
    gert::InfershapeContextPara para("FakeQuantWithMinMaxVarsPerChannelGradient",
                                     {
                                         {{{3, -1, -1}, {3, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3, -1, -1}, {3, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, -1, -1}, {-1}, {-1}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// unknown rank：-2 原样透传
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientInfershape, infershape_unknown_rank)
{
    gert::InfershapeContextPara para("FakeQuantWithMinMaxVarsPerChannelGradient",
                                     {
                                         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}, {-2}, {-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

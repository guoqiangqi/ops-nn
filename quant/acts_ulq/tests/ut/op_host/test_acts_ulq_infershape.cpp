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
#include "infer_shape_context_faker.h"
#include "infershape_case_executor.h"

class ActsUlqInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ActsUlqInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ActsUlqInfershapeTest TearDown" << std::endl; }
};

// positive: 3D x with scalar clamps — all four outputs inherit the x shape
TEST_F(ActsUlqInfershapeTest, infershape_3d_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}, {2, 4, 8}, {2, 4, 8}, {2, 4, 8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: scalar x (rank 0) with scalar clamps
TEST_F(ActsUlqInfershapeTest, infershape_scalar_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{}, {}, {}, {}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: rank-9 x — rank has no operator-level upper bound, all four outputs
// inherit the x shape unchanged
TEST_F(ActsUlqInfershapeTest, infershape_rank9_success)
{
    gert::InfershapeContextPara para(
        "ActsULQ",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
            {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                           {1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                           {1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                           {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// negative: clamp_min must hold exactly one element
TEST_F(ActsUlqInfershapeTest, infershape_clamp_min_size2_rejected)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// negative: clamp_max must hold exactly one element
TEST_F(ActsUlqInfershapeTest, infershape_clamp_max_size3_rejected)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// positive: dynamic clamp_min (-1 marker) is treated as unknown shape and accepted
TEST_F(ActsUlqInfershapeTest, infershape_dynamic_clamp_min_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}, {2, 4, 8}, {2, 4, 8}, {2, 4, 8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// negative: negative dim other than the -1/-2 dynamic markers yields a negative shape size,
// which differs from 1 and must be rejected
TEST_F(ActsUlqInfershapeTest, infershape_clamp_min_negative_dim_rejected)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-3}, {-3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// negative: clamp shape whose element count overflows int64 must be rejected
// (溢出乘积回绕为非 1 的负值，仍命中 size != 1 拒绝)
TEST_F(ActsUlqInfershapeTest, infershape_clamp_min_overflow_rejected)
{
    gert::InfershapeContextPara para(
        "ActsULQ",
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{9223372036854775807LL, 2}, {9223372036854775807LL, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
            {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
        });
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// positive: unknown-rank x ({-2} marker) — the four outputs are set to unknown rank
// and the clamp scalar checks are skipped for the unknown-rank form
TEST_F(ActsUlqInfershapeTest, infershape_unknown_rank_x_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}, {-2}, {-2}, {-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

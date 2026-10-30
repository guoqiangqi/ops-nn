/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_deformable_offsets_tiling.cpp
 * \brief
 */

#include "../../../../op_host/arch35/deformable_offsets_grad_tiling_arch35.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class DeformableOffsetsGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DeformableOffsetsGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DeformableOffsetsGradTiling TearDown" << std::endl; }
};

TEST_F(DeformableOffsetsGradTiling, deformable_offsets_grad_test_0)
{
    optiling::TilingPrepareForDeformableOffsetsGradCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "DeformableOffsetsGrad",
        {
            {{{72, 2, 45, 64}, {72, 2, 45, 64}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
            {{{72, 1, 17, 64}, {72, 1, 17, 64}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
            {{{72, 1, 9, 240}, {72, 1, 9, 240}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
        },
        {
            {{{72, 1, 17, 64}, {72, 1, 17, 64}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
            {{{72, 1, 9, 240}, {72, 1, 9, 240}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
        },
        {
            gert::TilingContextPara::OpAttr("strides",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 1})),
            gert::TilingContextPara::OpAttr("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2})),
            gert::TilingContextPara::OpAttr("ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({2, 5})),
            gert::TilingContextPara::OpAttr("dilations",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 1, 1})),
            gert::TilingContextPara::OpAttr("data_format", Ops::NN::AnyValue::CreateFrom<string>("NHWC")),
            gert::TilingContextPara::OpAttr("deformable_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(8)),
            gert::TilingContextPara::OpAttr("modulated", Ops::NN::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1000;
    string expectTilingData = "1000 64 64 64 1 2 2 1 1 2 2 5 72 64 17 1 1 9 8 810 0 1224 0 2430 0 78336 155520 ";
    // af885a2ac 清理 16M 系统 workspace 预留后，tiling 写入的 workspace 为 0
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// grad/x 元素数恰为 2^31（2147483648，超 INT32 上限 1），见证 tilingKey=1001 的 int64 索引路径分支
TEST_F(DeformableOffsetsGradTiling, deformable_offsets_grad_test_int64_tiling_key_1001)
{
    optiling::TilingPrepareForDeformableOffsetsGradCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "DeformableOffsetsGrad",
        {
            {{{2, 16384, 16384, 4}, {2, 16384, 16384, 4}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
            {{{2, 16384, 16384, 4}, {2, 16384, 16384, 4}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
            {{{2, 16384, 16384, 3}, {2, 16384, 16384, 3}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
        },
        {
            {{{2, 16384, 16384, 4}, {2, 16384, 16384, 4}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
            {{{2, 16384, 16384, 3}, {2, 16384, 16384, 3}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
        },
        {
            gert::TilingContextPara::OpAttr("strides",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})),
            gert::TilingContextPara::OpAttr("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})),
            gert::TilingContextPara::OpAttr("ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
            gert::TilingContextPara::OpAttr("dilations",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})),
            gert::TilingContextPara::OpAttr("data_format", Ops::NN::AnyValue::CreateFrom<string>("NHWC")),
            gert::TilingContextPara::OpAttr("deformable_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)),
            gert::TilingContextPara::OpAttr("modulated", Ops::NN::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1001;
    string expectTilingData = "1001 64 64 64 1 1 1 1 0 0 1 1 2 4 16384 16384 16384 16384 1 8388608 0 33554432 0 "
                              "25165824 0 2147483648 1610612736 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

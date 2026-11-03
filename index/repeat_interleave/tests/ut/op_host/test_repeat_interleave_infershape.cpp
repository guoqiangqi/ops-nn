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
 * \file test_repeat_interleave_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "../../../op_graph/repeat_interleave_proto.h"
#include "../../../op_host/repeat_interleave_default_axis.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"

static_assert(1000 == optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS, "proto and op host default axis values must match");

class RepeatInterleave : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RepeatInterleave SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RepeatInterleave TearDown" << std::endl; }
};

TEST_F(RepeatInterleave, RepeatInterleave_infershape_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;

    gert::StorageShape xShape = {{64}, {}};
    gert::StorageShape wShape = {{1}, {}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_rejects_empty_flatten_input)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;

    gert::StorageShape xShape = {{2, 0}, {}};
    gert::StorageShape repeatsShape = {{1}, {}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs(
                          {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS)}})
                      .InputShapes({&xShape, &repeatsShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_unknown_flatten_length_keeps_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;

    gert::StorageShape xShape = {{2, -1}, {}};
    gert::StorageShape repeatsShape = {{2}, {}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs(
                          {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS)}})
                      .InputShapes({&xShape, &repeatsShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    const gert::Shape* inferredYShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(inferredYShape, nullptr);
    ASSERT_EQ(inferredYShape->GetDimNum(), 1);
    ASSERT_EQ(inferredYShape->GetDim(0), -1);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_unknown_repeats_length_keeps_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;

    gert::StorageShape xShape = {{2, 3}, {}};
    gert::StorageShape repeatsShape = {{-1}, {}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs(
                          {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS)}})
                      .InputShapes({&xShape, &repeatsShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    const gert::Shape* inferredYShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(inferredYShape, nullptr);
    ASSERT_EQ(inferredYShape->GetDimNum(), 1);
    ASSERT_EQ(inferredYShape->GetDim(0), -1);
}

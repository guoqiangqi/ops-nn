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
#include <algorithm>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include "../../../op_graph/repeat_interleave_proto.h"
#include "../../../op_host/repeat_interleave_default_axis.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"

static_assert(1000 == optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS, "proto and op host default axis values must match");

namespace {
template <typename T>
gert::Tensor* CreateConstTensor(const std::vector<T>& data, ge::DataType dataType,
                                std::unique_ptr<uint8_t[]>& tensorHolder)
{
    size_t totalSize = 0;
    tensorHolder = gert::Tensor::CreateFollowing(static_cast<int64_t>(data.size()), dataType, totalSize);
    auto tensor = reinterpret_cast<gert::Tensor*>(tensorHolder.get());
    tensor->MutableStorageShape().AppendDim(static_cast<int64_t>(data.size()));
    tensor->MutableOriginShape().AppendDim(static_cast<int64_t>(data.size()));
    tensor->SetOriginFormat(ge::FORMAT_ND);
    tensor->SetStorageFormat(ge::FORMAT_ND);
    std::copy(data.begin(), data.end(), tensor->GetData<T>());
    return tensor;
}

template <typename T>
void ExpectFlattenShape(const std::vector<int64_t>& xDims, const std::vector<T>& repeats, ge::DataType repeatsDtype,
                        int64_t expectedOutputSize)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{}, {}};
    for (int64_t dim : xDims) {
        xShape.MutableStorageShape().AppendDim(dim);
        xShape.MutableOriginShape().AppendDim(dim);
    }
    gert::StorageShape yShape = {{}, {}};
    std::unique_ptr<uint8_t[]> repeatsTensorHolder;
    auto repeatsTensor = CreateConstTensor(repeats, repeatsDtype, repeatsTensorHolder);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, repeatsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(
                          {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS)}})
                      .InputShapes({&xShape, repeatsTensor})
                      .OutputShapes({&yShape})
                      .Build();

    auto context = holder.template GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const auto* outputShape = context->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    ASSERT_EQ(outputShape->GetDimNum(), 1);
    EXPECT_EQ(outputShape->GetDim(0), expectedOutputSize);
}

template <typename T>
void ExpectFlattenShapeFails(const std::vector<int64_t>& xDims, const std::vector<T>& repeats,
                             ge::DataType repeatsDtype)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{}, {}};
    for (int64_t dim : xDims) {
        xShape.MutableStorageShape().AppendDim(dim);
        xShape.MutableOriginShape().AppendDim(dim);
    }
    gert::StorageShape yShape = {{}, {}};
    std::unique_ptr<uint8_t[]> repeatsTensorHolder;
    auto repeatsTensor = CreateConstTensor(repeats, repeatsDtype, repeatsTensorHolder);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, repeatsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(
                          {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS)}})
                      .InputShapes({&xShape, repeatsTensor})
                      .OutputShapes({&yShape})
                      .Build();

    auto context = holder.template GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

} // namespace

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

TEST_F(RepeatInterleave, RepeatInterleave_infershape_explicit_axis_zero_repeats)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{2, 3}, {2, 3}};
    gert::StorageShape yShape = {{}, {}};
    std::unique_ptr<uint8_t[]> repeatsTensorHolder;
    auto repeatsTensor = CreateConstTensor<int32_t>({0}, ge::DT_INT32, repeatsTensorHolder);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .InputShapes({&xShape, repeatsTensor})
                      .OutputShapes({&yShape})
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const auto* outputShape = context->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    ASSERT_EQ(outputShape->GetDimNum(), 2);
    ASSERT_EQ(outputShape->GetDim(0), 0);
    ASSERT_EQ(outputShape->GetDim(1), 3);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_explicit_axis_negative_repeats_fails)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{2, 3}, {2, 3}};
    gert::StorageShape yShape = {{}, {}};
    std::unique_ptr<uint8_t[]> repeatsTensorHolder;
    auto repeatsTensor = CreateConstTensor<int32_t>({-1}, ge::DT_INT32, repeatsTensorHolder);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .InputShapes({&xShape, repeatsTensor})
                      .OutputShapes({&yShape})
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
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

TEST_F(RepeatInterleave, RepeatInterleave_infershape_even_unknown_dims_flatten_scalar_repeats)
{
    ExpectFlattenShape<int32_t>({-1, -1}, {2}, ge::DT_INT32, -1);
    ExpectFlattenShape<int64_t>({-1, -1}, {2}, ge::DT_INT64, -1);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_even_unknown_dims_with_known_dim_flatten_repeats)
{
    ExpectFlattenShape<int32_t>({-1, -1, 3}, {2}, ge::DT_INT32, -1);
    ExpectFlattenShape<int64_t>({-1, -1, 3}, {2}, ge::DT_INT64, -1);
    ExpectFlattenShape<int32_t>({-1, -1, 3}, {1, 2, 3, 4, 5, 6}, ge::DT_INT32, -1);
    ExpectFlattenShape<int64_t>({-1, -1, 3}, {1, 2, 3, 4, 5, 6}, ge::DT_INT64, -1);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_even_unknown_dims_flatten_length_six_repeats)
{
    ExpectFlattenShape<int32_t>({-1, -1}, {1, 2, 3, 4, 5, 6}, ge::DT_INT32, -1);
    ExpectFlattenShape<int64_t>({-1, -1}, {1, 2, 3, 4, 5, 6}, ge::DT_INT64, -1);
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

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_scalar_repeats_int32)
{
    ExpectFlattenShape<int32_t>({2, 3}, {2}, ge::DT_INT32, 12);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_scalar_repeats_int64)
{
    ExpectFlattenShape<int64_t>({2, 3}, {2}, ge::DT_INT64, 12);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_vector_repeats_int32)
{
    ExpectFlattenShape<int32_t>({2, 3}, {1, 2, 3, 4, 5, 6}, ge::DT_INT32, 21);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_vector_repeats_int64)
{
    ExpectFlattenShape<int64_t>({2, 3}, {1, 2, 3, 4, 5, 6}, ge::DT_INT64, 21);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_zero_repeats)
{
    ExpectFlattenShape<int32_t>({2, 3}, {0}, ge::DT_INT32, 0);
    ExpectFlattenShape<int64_t>({2, 3}, {0}, ge::DT_INT64, 0);
    ExpectFlattenShape<int32_t>({1}, {0}, ge::DT_INT32, 0);
    ExpectFlattenShape<int32_t>({2, 3}, {1, 0, 0, 0, 0, 0}, ge::DT_INT32, 1);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_negative_repeats_fails)
{
    ExpectFlattenShapeFails<int32_t>({2, 3}, {-1}, ge::DT_INT32);
    ExpectFlattenShapeFails<int64_t>({2, 3}, {-1}, ge::DT_INT64);
    ExpectFlattenShapeFails<int32_t>({2, 3}, {1, -1, 1, 1, 1, 1}, ge::DT_INT32);
    ExpectFlattenShapeFails<int64_t>({2, 3}, {1, -1, 1, 1, 1, 1}, ge::DT_INT64);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_overflow_repeats_fails)
{
    ExpectFlattenShapeFails<int64_t>({2}, {9223372036854775807}, ge::DT_INT64);
    ExpectFlattenShapeFails<int64_t>({2}, {4611686018427387904}, ge::DT_INT64);
}

TEST_F(RepeatInterleave, RepeatInterleave_infershape_flatten_max_repeats_boundary)
{
    ExpectFlattenShape<int64_t>({2}, {4611686018427387903}, ge::DT_INT64, 9223372036854775806);
}

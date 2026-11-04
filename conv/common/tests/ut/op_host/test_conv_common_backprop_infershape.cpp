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
 * \file test_conv_common_backprop_infershape.cpp
 * \brief UT for conv_backprop_infershape.cpp shared by the conv backprop / transpose families.
 */

#include <vector>

#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "../../../../common/op_host/conv_backprop_infershape.h"

namespace {
using namespace Ops::NN::Conv;

constexpr size_t CONV_BACKPROP_INPUT_NUM = 3;

std::vector<int64_t> MakeStrides(size_t dimNum)
{
    return std::vector<int64_t>(dimNum, 1);
}

// Const input tensor holder for the const-input slot (index 1) of the backprop fakers.
class ConstTensor {
public:
    ConstTensor(const std::vector<int64_t>& data, const std::vector<int64_t>& shape, ge::DataType dtype)
    {
        size_t totalSize = 0;
        buffer_ = gert::Tensor::CreateFollowing(static_cast<int64_t>(data.size()), dtype, totalSize);
        tensor_ = reinterpret_cast<gert::Tensor*>(buffer_.get());
        for (auto dim : shape) {
            tensor_->MutableStorageShape().AppendDim(dim);
            tensor_->MutableOriginShape().AppendDim(dim);
        }
        tensor_->SetDataType(dtype);
        if (dtype == ge::DT_INT64) {
            (void)memcpy_s(tensor_->GetData<uint8_t>(), totalSize - sizeof(gert::Tensor), data.data(),
                           data.size() * sizeof(int64_t));
        } else if (dtype == ge::DT_INT32) {
            std::vector<int32_t> data32(data.begin(), data.end());
            (void)memcpy_s(tensor_->GetData<uint8_t>(), totalSize - sizeof(gert::Tensor), data32.data(),
                           data32.size() * sizeof(int32_t));
        }
    }
    gert::Tensor* get() const { return tensor_; }

private:
    std::unique_ptr<uint8_t[]> buffer_;
    gert::Tensor* tensor_ = nullptr;
};

void SetOutputShapeDims(gert::InferShapeContext* context, const std::vector<int64_t>& dims)
{
    auto shape = context->GetOutputShape(0);
    shape->SetDimNum(dims.size());
    for (size_t idx = 0; idx < dims.size(); ++idx) {
        shape->SetDim(idx, dims[idx]);
    }
}
} // namespace

class ConvCommonBackpropInferShapeTest : public testing::Test {};

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropNullContext)
{
    EXPECT_EQ(InferShapeForConvBackprop(nullptr, 1, "filter_size", 4), ge::GRAPH_FAILED);
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropNullConstTensor)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, nullptr, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"from_depthwise", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    EXPECT_EQ(InferShapeForConvBackprop(holder.GetContext<gert::InferShapeContext>(), 1, "filter_size", 4),
              ge::GRAPH_FAILED);
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropUnknownRank)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{-2}, {-2}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({-2}, {-2}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackprop(context, 1, "filter_size", 4), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[-1, -1, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropUnknownShape)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{-1}, {-1}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({-1}, {-1}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackprop(context, 1, "filter_size", 4), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[-1, -1, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropDimMismatch)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{3, 3, 128}, {3, 3, 128}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({3, 3, 128}, {3}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    EXPECT_EQ(InferShapeForConvBackprop(holder.GetContext<gert::InferShapeContext>(), 1, "filter_size", 4),
              ge::GRAPH_FAILED);
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropConstTensorData)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};

    gert::StorageShape filterShape = {{3, 3, 128, 256}, {3, 3, 128, 256}};
    ConstTensor int64Tensor({3, 3, 128, 256}, {4}, ge::DT_INT64);
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, int64Tensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackprop(context, 1, "filter_size", 4), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[3, 3, 128, 256]");

    gert::StorageShape filterShape32 = {{3, 3, 64, 128}, {3, 3, 64, 128}};
    ConstTensor int32Tensor({3, 3, 64, 128}, {4}, ge::DT_INT32);
    gert::StorageShape yShape2 = {{}, {}};
    auto holder2 = gert::InferShapeContextFaker()
                       .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&xShape, int32Tensor.get(), &dedyShape})
                       .OutputShapes({&yShape2})
                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .Build();
    auto context2 = holder2.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackprop(context2, 1, "filter_size", 4), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context2->GetOutputShape(0)), "[3, 3, 64, 128]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropInvalidDtype)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{3, 3, 128, 256}, {3, 3, 128, 256}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor floatTensor({3, 3, 128, 256}, {4}, ge::DT_FLOAT);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, floatTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    EXPECT_EQ(InferShapeForConvBackprop(holder.GetContext<gert::InferShapeContext>(), 1, "filter_size", 4),
              ge::GRAPH_FAILED);
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropDynamicInput)
{
    gert::StorageShape xShape = {{-1, 128, 16, 16}, {-1, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{3, 3, 128, 256}, {3, 3, 128, 256}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({3, 3, 128, 256}, {4}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackprop(context, 1, "filter_size", 4), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[-1, -1, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferInputShapeWhenConstInvisible)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape filterShape = {{3, 64, 128, 256}, {3, 64, 128, 256}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &filterShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {-1, -1, -1, -1});
    ASSERT_EQ(PartialInferInputShapeWhenConstInvisible(context, 1, 2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[-1, 128, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferInputShapeAlreadyKnown)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape filterShape = {{3, 3, 64, 256}, {3, 3, 64, 256}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{2, -1, -1, -1}, {2, -1, -1, -1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &filterShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {2, -1, -1, -1});
    ASSERT_EQ(PartialInferInputShapeWhenConstInvisible(context, 1, 2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[2, -1, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferInputShapeUnsupportedFormat)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape filterShape = {{3, 3, 64, 256}, {3, 3, 64, 256}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &filterShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {-1, -1, -1, -1});
    ASSERT_EQ(PartialInferInputShapeWhenConstInvisible(context, 1, 2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[-1, -1, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferInputShapeUnknownFilter)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape filterShape = {{-2}, {-2}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &filterShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {-1, -1, -1, -1});
    ASSERT_EQ(PartialInferInputShapeWhenConstInvisible(context, 1, 2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[-1, -1, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeRangeForConvBackprop)
{
    gert::Shape xMin = {1, 128, 16, 16};
    gert::Shape xMax = {1, 128, 32, 32};
    gert::Shape wMin = {3, 3, 128, 256};
    gert::Shape wMax = {3, 3, 128, 256};
    gert::Shape yMin;
    gert::Shape yMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> wRange(&wMin, &wMax);
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInputNum(CONV_BACKPROP_INPUT_NUM)
                      .InputShapeRanges({&xRange, &wRange, &xRange})
                      .OutputShapeRanges({&yRange})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_EQ(InferShapeRangeForConvBackprop(context, 1, 2), ge::GRAPH_SUCCESS);
    auto range = context->GetOutputShapeRange(0);
    EXPECT_EQ(Ops::Base::ToString(*range->GetMin()), "[0, 6, 1, 1]");
    EXPECT_EQ(Ops::Base::ToString(*range->GetMax()), "[-1, 6, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeRangeForConvBackpropStaticMin)
{
    gert::Shape xMin = {1, 128, 16, 16};
    gert::Shape xMax = {1, 128, 32, 32};
    gert::Shape wMin = {3, 3, 128, 256};
    gert::Shape wMax = {3, 3, 128, 256};
    gert::Shape yMin = {2, 300, 12, 12};
    gert::Shape yMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> wRange(&wMin, &wMax);
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInputNum(CONV_BACKPROP_INPUT_NUM)
                      .InputShapeRanges({&xRange, &wRange, &xRange})
                      .OutputShapeRanges({&yRange})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeRangeContext>();
    auto minShape = context->GetOutputShapeRange(0)->GetMin();
    auto maxShape = context->GetOutputShapeRange(0)->GetMax();
    maxShape->SetDimNum(4);
    minShape->SetDimNum(4);
    minShape->SetDim(0, 2);
    minShape->SetDim(1, 300);
    minShape->SetDim(2, 12);
    minShape->SetDim(3, 12);
    ASSERT_EQ(InferShapeRangeForConvBackprop(context, 1, 1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShapeRange(0)->GetMin()), "[2, 300, 12, 12]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShapeRange(0)->GetMax()), "[2, 300, 12, 12]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeRangeForConvBackpropUnsupportedFormat)
{
    gert::Shape xMin = {1, 128, 16, 16};
    gert::Shape xMax = {1, 128, 32, 32};
    gert::Shape wMin = {3, 3, 128, 256};
    gert::Shape wMax = {3, 3, 128, 256};
    gert::Shape yMin;
    gert::Shape yMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> wRange(&wMin, &wMax);
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInputNum(CONV_BACKPROP_INPUT_NUM)
                      .InputShapeRanges({&xRange, &wRange, &xRange})
                      .OutputShapeRanges({&yRange})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_EQ(InferShapeRangeForConvBackprop(context, 1, 1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMin()->GetDimNum(), 4u);
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeRangeForConvBackpropShortFilterRange)
{
    gert::Shape xMin = {1, 128, 16, 16};
    gert::Shape xMax = {1, 128, 32, 32};
    gert::Shape wMin = {3, 3, 128};
    gert::Shape wMax = {3, 3, 128};
    gert::Shape yMin;
    gert::Shape yMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> wRange(&wMin, &wMax);
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInputNum(CONV_BACKPROP_INPUT_NUM)
                      .InputShapeRanges({&xRange, &wRange, &xRange})
                      .OutputShapeRanges({&yRange})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_EQ(InferShapeRangeForConvBackprop(context, 1, 1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMin()->GetDimNum(), 0u);
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferFilterShapeWhenConstInvisible)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &xShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {-1, -1, -1, -1});
    ASSERT_EQ(PartialInferFilterShapeWhenConstInvisible(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[256, 64, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferFilterShapeAlreadyKnown)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &xShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {256, 64, -1, -1});
    ASSERT_EQ(PartialInferFilterShapeWhenConstInvisible(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[256, 64, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferFilterShapeInvalidGroups)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &xShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {-1, -1, -1, -1});
    EXPECT_EQ(PartialInferFilterShapeWhenConstInvisible(context), ge::GRAPH_FAILED);

    gert::StorageShape yShape2 = {{}, {}};
    auto holder2 = gert::InferShapeContextFaker()
                       .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&xShape, &xShape, &dedyShape})
                       .OutputShapes({&yShape2})
                       .NodeAttrs({{"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .Build();
    auto context2 = holder2.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context2, {-1, -1, -1, -1});
    EXPECT_EQ(PartialInferFilterShapeWhenConstInvisible(context2), ge::GRAPH_FAILED);
}

TEST_F(ConvCommonBackpropInferShapeTest, PartialInferFilterShapeChannelNotDivisible)
{
    gert::StorageShape xShape = {{2, 127, 16, 16}, {2, 127, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape yShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &xShape, &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    SetOutputShapeDims(context, {-1, -1, -1, -1});
    EXPECT_EQ(PartialInferFilterShapeWhenConstInvisible(context), ge::GRAPH_FAILED);
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConv2DBackpropFilterDepthwise)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{3, 3, 128, 256}, {3, 3, 128, 256}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({3, 3, 128, 256}, {4}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"from_depthwise", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConv2DBackpropFilter(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[9, 1, 128, 256]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConv2DBackpropFilterDepthwiseHwcn)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{3, 3, 128, 256}, {3, 3, 128, 256}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({3, 3, 128, 256}, {4}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"from_depthwise", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"output_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConv2DBackpropFilter(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[3, 3, 1, 32768]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConv2DBackpropFilterPartialInfer)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape filterShape = {{-1}, {-1}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({-1}, {-1}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(MakeStrides(4))},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"from_depthwise", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConv2DBackpropFilter(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[256, 64, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferDataTypeForConv2DBackpropFilter)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType filterSizeDtype = ge::DT_INT64;
    ge::DataType dedyDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .InputDataTypes({&xDtype, &filterSizeDtype, &dedyDtype})
                      .OutputDataTypes({&yDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(InferDataTypeForConv2DBackpropFilter(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);

    ge::DataType yDtype2 = ge::DT_UNDEFINED;
    auto holder2 = gert::InferDataTypeContextFaker()
                       .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                       .IrInstanceNum({1, 1, 1})
                       .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                       .InputDataTypes({&dedyDtype, &filterSizeDtype, &dedyDtype})
                       .OutputDataTypes({&yDtype2})
                       .Build();
    auto context2 = holder2.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(InferDataTypeForConv2DBackpropFilter(context2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context2->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST_F(ConvCommonBackpropInferShapeTest, InferDataTypeForConvBackpropInputAndTranspose)
{
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType bf16Dtype = ge::DT_BF16;
    ge::DataType outDtype = ge::DT_UNDEFINED;
    auto inputHolder = gert::InferDataTypeContextFaker()
                           .NodeIoNum(2, 1)
                           .IrInstanceNum({1, 1})
                           .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                           .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                           .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                           .InputDataTypes({&xDtype, &bf16Dtype})
                           .OutputDataTypes({&outDtype})
                           .Build();
    auto inputContext = inputHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(InferDataTypeForConvBackpropInputV2(inputContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(inputContext->GetOutputDataType(0), ge::DT_BF16);

    ge::DataType int8Dtype = ge::DT_INT8;
    ge::DataType outDtype2 = ge::DT_UNDEFINED;
    auto transposeHolder = gert::InferDataTypeContextFaker()
                               .NodeIoNum(2, 1)
                               .IrInstanceNum({1, 1})
                               .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                               .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                               .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                               .InputDataTypes({&xDtype, &int8Dtype})
                               .OutputDataTypes({&outDtype2})
                               .Build();
    auto transposeContext = transposeHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(InferDataTypeForConvTransposeV2(transposeContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(transposeContext->GetOutputDataType(0), ge::DT_INT32);

    ge::DataType fp16Dtype = ge::DT_FLOAT16;
    ge::DataType outDtype3 = ge::DT_UNDEFINED;
    auto transposeHolder2 = gert::InferDataTypeContextFaker()
                                .NodeIoNum(2, 1)
                                .IrInstanceNum({1, 1})
                                .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                                .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                                .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                                .InputDataTypes({&xDtype, &fp16Dtype})
                                .OutputDataTypes({&outDtype3})
                                .Build();
    auto transposeContext2 = transposeHolder2.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(InferDataTypeForConvTransposeV2(transposeContext2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(transposeContext2->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(ConvCommonBackpropInferShapeTest, CheckOutputAllZero)
{
    gert::Shape zeroShape = {0, 0, 0, 0};
    EXPECT_TRUE(CheckOutputAllZero(&zeroShape));
    gert::Shape notZeroShape = {0, 1, 0, 0};
    EXPECT_FALSE(CheckOutputAllZero(&notZeroShape));

    gert::StorageShape xShape = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    gert::StorageShape yShape = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    gert::Shape zeroFrom2d = {0, 0, 1, 0, 0};
    EXPECT_TRUE(CheckOutputAllZeroFrom2D(context, &zeroFrom2d, 2));
    gert::Shape notZeroFrom2d = {0, 0, 2, 0, 0};
    EXPECT_FALSE(CheckOutputAllZeroFrom2D(context, &notZeroFrom2d, 2));
    gert::Shape wrongRank = {0, 0, 0, 0};
    EXPECT_FALSE(CheckOutputAllZeroFrom2D(context, &wrongRank, 2));
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropExtend3D)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape inputSizeShape = {{1, 32, 16, 16}, {1, 32, 16, 16}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({1, 32, 16, 16}, {4}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackpropExtend3D(context, 1, "input_size"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[1, 32, 1, 16, 16]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropExtend3DNdHwc)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape inputSizeShape = {{2, 16, 16, 32}, {2, 16, 16, 32}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({2, 16, 16, 32}, {4}, ge::DT_INT32);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackpropExtend3D(context, 1, "input_size"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[2, 1, 16, 16, 32]");
}

TEST_F(ConvCommonBackpropInferShapeTest, InferShapeForConvBackpropExtend3DInvalidCases)
{
    EXPECT_EQ(InferShapeForConvBackpropExtend3D(nullptr, 1, "input_size"), ge::GRAPH_FAILED);

    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};

    gert::StorageShape wrongRankShape = {{1, 2, 3}, {1, 2, 3}};
    ConstTensor wrongRankTensor({1, 2, 3}, {3}, ge::DT_INT64);
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, wrongRankTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    EXPECT_EQ(InferShapeForConvBackpropExtend3D(holder.GetContext<gert::InferShapeContext>(), 1, "input_size"),
              ge::GRAPH_FAILED);

    gert::StorageShape unknownShape = {{-1}, {-1}};
    ConstTensor unknownTensor({-1}, {-1}, ge::DT_INT64);
    gert::StorageShape yShape2 = {{}, {}};
    auto holder2 = gert::InferShapeContextFaker()
                       .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&xShape, unknownTensor.get(), &dedyShape})
                       .OutputShapes({&yShape2})
                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .Build();
    auto context2 = holder2.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackpropExtend3D(context2, 1, "input_size"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context2->GetOutputShape(0)), "[-1, -1, -1, -1, -1]");

    gert::StorageShape sizeShape = {{4}, {4}};
    gert::StorageShape yShape3 = {{}, {}};
    auto holder3 = gert::InferShapeContextFaker()
                       .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&xShape, &sizeShape, &dedyShape})
                       .OutputShapes({&yShape3})
                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .Build();
    auto context3 = holder3.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(InferShapeForConvBackpropExtend3D(context3, 1, "input_size"), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context3->GetOutputShape(0)), "[-1, -1, -1, -1, -1]");
}

TEST_F(ConvCommonBackpropInferShapeTest, SetOutputShapeDimInvalidFormatAndDtype)
{
    gert::StorageShape xShape = {{2, 128, 16, 16}, {2, 128, 16, 16}};
    gert::StorageShape dedyShape = {{2, 256, 16, 16}, {2, 256, 16, 16}};
    gert::StorageShape sizeShape = {{1, 32, 16, 16}, {1, 32, 16, 16}};
    gert::StorageShape yShape = {{}, {}};
    ConstTensor constTensor({1, 32, 16, 16}, {4}, ge::DT_INT64);
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, constTensor.get(), &dedyShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    gert::Shape output;
    EXPECT_EQ(SetOutputShapeDim(context, constTensor.get(), &output), ge::GRAPH_FAILED);

    ConstTensor floatTensor({1, 32, 16, 16}, {4}, ge::DT_FLOAT);
    gert::StorageShape yShape2 = {{}, {}};
    auto holder2 = gert::InferShapeContextFaker()
                       .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&xShape, floatTensor.get(), &dedyShape})
                       .OutputShapes({&yShape2})
                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                       .Build();
    gert::Shape output2;
    EXPECT_EQ(SetOutputShapeDim(holder2.GetContext<gert::InferShapeContext>(), floatTensor.get(), &output2),
              ge::GRAPH_FAILED);

    ConstTensor dhwcnTensor({2, 16, 16, 32}, {4}, ge::DT_INT64);
    gert::StorageShape dhwcnShape = {{2, 16, 16, 32}, {2, 16, 16, 32}};
    gert::StorageShape yShape3 = {{}, {}};
    auto holder3 = gert::InferShapeContextFaker()
                       .NodeIoNum(CONV_BACKPROP_INPUT_NUM, 1)
                       .IrInstanceNum({1, 1, 1})
                       .InputShapes({&xShape, dhwcnTensor.get(), &dedyShape})
                       .OutputShapes({&yShape3})
                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                       .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                       .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                       .Build();
    gert::Shape output3;
    output3.SetDimNum(5);
    ASSERT_EQ(SetOutputShapeDim(holder3.GetContext<gert::InferShapeContext>(), dhwcnTensor.get(), &output3),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(output3), "[1, 2, 16, 16, 32]");
}

TEST_F(ConvCommonBackpropInferShapeTest, GetConvBackpropIndex)
{
    EXPECT_EQ(GetConvBackpropIndex(ge::FORMAT_NCDHW), 2);
    EXPECT_EQ(GetConvBackpropIndex(ge::FORMAT_NDHWC), 1);
    EXPECT_EQ(GetConvBackpropIndex(ge::FORMAT_DHWCN), 0);
    EXPECT_EQ(GetConvBackpropIndex(ge::FORMAT_NCHW), -1);
}

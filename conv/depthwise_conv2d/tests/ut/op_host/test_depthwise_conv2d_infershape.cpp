/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_depthwise_conv2d_infershape.cpp
 * \brief 覆盖DepthwiseConv2D RT2.0 InferShape校验规格：
 *        静态/动态/unknown_rank shape推导；SAME/VALID/_padding padding推导；
 *        静态weight约束；dtype一致性校验（INT16+INT8混合精度除外）；零张量检查；
 *        InferShapeRange输出range推导。
 */

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "infer_datatype_context_faker.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

#include <string>
#include <utility>
#include <vector>

const char* const DEFAULT_ATTR_VAL = "";

class DepthwiseConv2DRuntimeInferShape : public testing::Test {};

struct DepthwiseInferOpt {
    std::vector<int64_t> strides{1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilations{1, 1, 1, 1};
    const char* dataFormat = "NCHW";
    const char* padding = DEFAULT_ATTR_VAL;
    std::vector<int64_t> paddingList{0, 0, 0, 0};
    ge::Format xFmt = ge::FORMAT_NCHW;
    ge::Format wFmt = ge::FORMAT_NCHW;
    ge::Format yFmt = ge::FORMAT_NCHW;
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType wDtype = ge::DT_FLOAT16;
};

static std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeDepthwiseAttrs(const DepthwiseInferOpt& opt)
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.strides)},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.dilations)},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.pads)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(opt.dataFormat)},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.paddingList)},
            {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(opt.padding)}};
}

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
    }
    return shape;
}

static ge::graphStatus RunDepthwiseInfer(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims,
                                         std::string* yStr, const DepthwiseInferOpt& opt = {},
                                         const std::vector<int64_t>* biasDims = nullptr)
{
    gert::StorageShape xShape = MakeStorageShape(xDims);
    gert::StorageShape wShape = MakeStorageShape(wDims);
    gert::StorageShape yShape;
    gert::StorageShape biasShape;
    std::vector<gert::StorageShape*> inputs{&xShape, &wShape};
    if (biasDims != nullptr) {
        biasShape = MakeStorageShape(*biasDims);
        inputs.push_back(&biasShape);
    }

    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(inputs.size(), 1).IrInstanceNum(std::vector<uint32_t>(inputs.size(), 1u));
    faker.NodeInputTd(0, opt.xDtype, opt.xFmt, ge::FORMAT_RESERVED);
    faker.NodeInputTd(1, opt.wDtype, opt.wFmt, ge::FORMAT_RESERVED);
    if (biasDims != nullptr) {
        faker.NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_RESERVED);
    }
    faker.NodeOutputTd(0, ge::DT_FLOAT16, opt.yFmt, ge::FORMAT_RESERVED);
    faker.NodeAttrs(MakeDepthwiseAttrs(opt)).InputShapes(inputs).OutputShapes({&yShape});
    auto holder = faker.Build();
    auto* inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_shape;
    const ge::graphStatus ret = inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
    if (yStr != nullptr && ret == ge::GRAPH_SUCCESS) {
        *yStr = Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0));
    }
    return ret;
}

static ge::graphStatus RunDepthwiseRange(const gert::Shape& xMin, const gert::Shape& xMax, const gert::Shape& wMin,
                                         const gert::Shape& wMax, std::string* yMinStr, std::string* yMaxStr,
                                         const DepthwiseInferOpt& opt)
{
    gert::Shape xMinShape = xMin;
    gert::Shape xMaxShape = xMax;
    gert::Shape wMinShape = wMin;
    gert::Shape wMaxShape = wMax;
    gert::Shape yMin{};
    gert::Shape yMax{};
    gert::Range<gert::Shape> xRange(&xMinShape, &xMaxShape);
    gert::Range<gert::Shape> wRange(&wMinShape, &wMaxShape);
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, opt.xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, opt.wFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, opt.yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeDepthwiseAttrs(opt))
                      .InputShapeRanges({&xRange, &wRange})
                      .OutputShapeRanges({&yRange})
                      .Build();
    auto* inferRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_shape_range;
    const ge::graphStatus ret = inferRangeFunc(holder.GetContext<gert::InferShapeRangeContext>());
    if (ret == ge::GRAPH_SUCCESS) {
        *yMinStr = Ops::Base::ToString(
            *holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0)->GetMin());
        *yMaxStr = Ops::Base::ToString(
            *holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0)->GetMax());
    }
    return ret;
}

TEST_F(DepthwiseConv2DRuntimeInferShape, staticNchwSuccess)
{
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, 222, 222]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, staticNhwcHwcnSuccess)
{
    DepthwiseInferOpt opt;
    opt.xFmt = ge::FORMAT_NHWC;
    opt.wFmt = ge::FORMAT_HWCN;
    opt.yFmt = ge::FORMAT_NHWC;
    opt.dataFormat = "NHWC";
    std::string y;
    // HWCN weight [kh, kw, kc, kn]: outC = kn * kc = 3
    ASSERT_EQ(RunDepthwiseInfer({1, 224, 224, 3}, {3, 3, 1, 3}, &y, opt), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 222, 222, 3]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, withBiasSuccess)
{
    std::string y;
    const std::vector<int64_t> biasDims = {3};
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, {}, &biasDims), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, 222, 222]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, paddingSameSuccess)
{
    DepthwiseInferOpt opt;
    opt.padding = "SAME";
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, 224, 224]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, paddingValidSuccess)
{
    DepthwiseInferOpt opt;
    opt.padding = "VALID";
    opt.pads = {2, 2, 2, 2};
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, 222, 222]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, paddingListOverrideSuccess)
{
    DepthwiseInferOpt opt;
    opt.paddingList = {1, 1, 1, 1};
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, 224, 224]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, dynamicHwSuccess)
{
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, -1, -1}, {3, 1, 3, 3}, &y), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, -1, -1]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, dynamicChannelCompletionSuccess)
{
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, -1, -1, -1}, {3, 1, 3, 3}, &y), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, -1, -1]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, unknownRankSuccess)
{
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({-2}, {3, 1, 3, 3}, &y), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[-1, 3, -1, -1]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, zeroTensorInputSuccess)
{
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 0, 5}, {3, 1, 1, 1}, &y), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, 0, 5]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, zeroTensorNegativeOutputFail)
{
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 0, 5}, {3, 1, 3, 3}, &y), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, nonzeroInputNegativeOutputFail)
{
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 10, 10}, {3, 1, 20, 20}, &y), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, dtypeMismatchFail)
{
    DepthwiseInferOpt opt;
    opt.wDtype = ge::DT_INT8;
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, mixedPrecisionSuccess)
{
    DepthwiseInferOpt opt;
    opt.xDtype = ge::DT_INT16;
    opt.wDtype = ge::DT_INT8;
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 3, 222, 222]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, dynamicFilterFail)
{
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, -1, 3, 3}, &y), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, filterZeroHwFail)
{
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 0, 3}, &y), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, invalidXFormatFail)
{
    DepthwiseInferOpt opt;
    opt.xFmt = ge::FORMAT_ND;
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, non4DXFail)
{
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224}, {3, 1, 3, 3}, &y), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, invalidDataFormatAttrFail)
{
    DepthwiseInferOpt opt;
    opt.dataFormat = "NDHWC";
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, invalidPaddingStrFail)
{
    DepthwiseInferOpt opt;
    opt.padding = "CAUSAL";
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, negativePadsFail)
{
    DepthwiseInferOpt opt;
    opt.pads = {-1, 0, 0, 0};
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferShapeRangeExplicit)
{
    DepthwiseInferOpt opt;
    opt.strides = {1, 1, 2, 2};
    opt.pads = {0, 0, 0, 0};
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunDepthwiseRange({1, 32, 1, 1}, {4, 32, 10, 20}, {64, 32, 3, 3}, {64, 32, 3, 3}, &yMin, &yMax, opt),
              ge::GRAPH_SUCCESS);
    ASSERT_EQ(yMin, "[1, 2048, 1, 1]");
    ASSERT_EQ(yMax, "[4, 2048, 4, 9]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferShapeRangeSame)
{
    DepthwiseInferOpt opt;
    opt.strides = {1, 1, 2, 2};
    opt.padding = "SAME";
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunDepthwiseRange({1, 32, 1, 1}, {4, 32, 10, 20}, {64, 32, 3, 3}, {64, 32, 3, 3}, &yMin, &yMax, opt),
              ge::GRAPH_SUCCESS);
    ASSERT_EQ(yMin, "[1, 2048, 1, 1]");
    ASSERT_EQ(yMax, "[4, 2048, 5, 10]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferShapeRangeCFromFilter)
{
    DepthwiseInferOpt opt;
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunDepthwiseRange({1, 32, 8, 8}, {4, 32, 8, 8}, {8, 32, 3, 3}, {128, 32, 3, 3}, &yMin, &yMax, opt),
              ge::GRAPH_SUCCESS);
    ASSERT_EQ(yMin, "[1, 256, 6, 6]");
    ASSERT_EQ(yMax, "[4, 4096, 6, 6]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, nullInferShapeContext)
{
    auto* inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    ASSERT_EQ(inferShapeFunc(nullptr), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, nullInferShapeRangeContext)
{
    auto* inferRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_shape_range;
    ASSERT_NE(inferRangeFunc, nullptr);
    ASSERT_EQ(inferRangeFunc(nullptr), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, stridesSizeNot4Fail)
{
    DepthwiseInferOpt opt;
    opt.strides = {1, 1, 1};
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, dilationsSizeNot4Fail)
{
    DepthwiseInferOpt opt;
    opt.dilations = {1, 1};
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, xYFormatMismatchFail)
{
    DepthwiseInferOpt opt;
    opt.xFmt = ge::FORMAT_NCHW;
    opt.yFmt = ge::FORMAT_NHWC;
    std::string y;
    EXPECT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {3, 1, 3, 3}, &y, opt), ge::GRAPH_FAILED);
}

// RT1.0 零张量路径：filterN/filterC 为 0 时输出通道为 0
TEST_F(DepthwiseConv2DRuntimeInferShape, filterNZeroTensorSuccess)
{
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {0, 1, 3, 3}, &y), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 0, 222, 222]");
}

TEST_F(DepthwiseConv2DRuntimeInferShape, filterCZeroTensorSuccess)
{
    std::string y;
    ASSERT_EQ(RunDepthwiseInfer({1, 3, 224, 224}, {4, 0, 3, 3}, &y), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y, "[1, 0, 222, 222]");
}

// 零张量动态下界：输入 range 下界为 0 时输出 range 下界保持 0 而非 1
TEST_F(DepthwiseConv2DRuntimeInferShape, inferShapeRangeZeroTensorLowerBound)
{
    DepthwiseInferOpt opt;
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunDepthwiseRange({1, 4, 0, 5}, {1, 4, 10, 20}, {4, 1, 3, 3}, {4, 1, 3, 3}, &yMin, &yMax, opt),
              ge::GRAPH_SUCCESS);
    // H: low=(0-2-1)+1=-2→下界0；high=(10-2-1)+1=8。W: low=(5-2-1)+1=3；high=(20-2-1)+1=18
    ASSERT_EQ(yMin, "[1, 4, 0, 3]");
    ASSERT_EQ(yMax, "[1, 4, 8, 18]");
}

// SAME + H/W 上界未知：输出上界保持 -1
TEST_F(DepthwiseConv2DRuntimeInferShape, inferShapeRangeSameUnknownHigh)
{
    DepthwiseInferOpt opt;
    opt.strides = {1, 1, 1, 1};
    opt.padding = "SAME";
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunDepthwiseRange({1, 4, 1, 1}, {1, 4, -1, -1}, {4, 1, 3, 3}, {4, 1, 3, 3}, &yMin, &yMax, opt),
              ge::GRAPH_SUCCESS);
    ASSERT_EQ(yMin, "[1, 4, 1, 1]");
    ASSERT_EQ(yMax, "[1, 4, -1, -1]");
}

// HWCN filter 的 range 推导（NHWC 输出排布）
TEST_F(DepthwiseConv2DRuntimeInferShape, inferShapeRangeHwcnFilter)
{
    DepthwiseInferOpt opt;
    opt.xFmt = ge::FORMAT_NHWC;
    opt.wFmt = ge::FORMAT_HWCN;
    opt.yFmt = ge::FORMAT_NHWC;
    opt.dataFormat = "NHWC";
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunDepthwiseRange({1, 8, 8, 4}, {1, 16, 16, 4}, {3, 3, 4, 1}, {3, 3, 4, 1}, &yMin, &yMax, opt),
              ge::GRAPH_SUCCESS);
    // H: (8-2-1)+1=6 ~ (16-2-1)+1=14；W 同；C=filterN*filterC=4
    ASSERT_EQ(yMin, "[1, 6, 6, 4]");
    ASSERT_EQ(yMax, "[1, 14, 14, 4]");
}

static ge::graphStatus RunDepthwiseInferDataType(ge::DataType xDtype, ge::DataType& yDtype)
{
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, xDtype, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, xDtype, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .Build();
    auto* inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_datatype;
    const ge::graphStatus ret = inferDataTypeFunc(holder.GetContext<gert::InferDataTypeContext>());
    if (ret == ge::GRAPH_SUCCESS) {
        yDtype = holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(0);
    }
    return ret;
}

// RT1.0 outputDataType 规则：INT8/INT4/INT16 量化输入输出 INT32，其余与输入一致
TEST_F(DepthwiseConv2DRuntimeInferShape, inferDataTypeInt8ToInt32)
{
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunDepthwiseInferDataType(ge::DT_INT8, yDtype), ge::GRAPH_SUCCESS);
    ASSERT_EQ(yDtype, ge::DT_INT32);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferDataTypeInt4ToInt32)
{
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunDepthwiseInferDataType(ge::DT_INT4, yDtype), ge::GRAPH_SUCCESS);
    ASSERT_EQ(yDtype, ge::DT_INT32);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferDataTypeInt16ToInt32)
{
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunDepthwiseInferDataType(ge::DT_INT16, yDtype), ge::GRAPH_SUCCESS);
    ASSERT_EQ(yDtype, ge::DT_INT32);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferDataTypeFp16Passthrough)
{
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunDepthwiseInferDataType(ge::DT_FLOAT16, yDtype), ge::GRAPH_SUCCESS);
    ASSERT_EQ(yDtype, ge::DT_FLOAT16);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferDataTypeBf16Passthrough)
{
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunDepthwiseInferDataType(ge::DT_BF16, yDtype), ge::GRAPH_SUCCESS);
    ASSERT_EQ(yDtype, ge::DT_BF16);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferDataTypeFp32Passthrough)
{
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunDepthwiseInferDataType(ge::DT_FLOAT, yDtype), ge::GRAPH_SUCCESS);
    ASSERT_EQ(yDtype, ge::DT_FLOAT);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, inferDataTypeHifloat8Passthrough)
{
    ge::DataType yDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunDepthwiseInferDataType(ge::DT_HIFLOAT8, yDtype), ge::GRAPH_SUCCESS);
    ASSERT_EQ(yDtype, ge::DT_HIFLOAT8);
}

TEST_F(DepthwiseConv2DRuntimeInferShape, nullInferDataTypeContext)
{
    auto* inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);
    ASSERT_EQ(inferDataTypeFunc(nullptr), ge::GRAPH_FAILED);
}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_extend_conv2d_inferdatatype_pass.cpp
 * \brief
 */
#include <vector>
#include "gtest/gtest.h"
#include "kernel_run_context_faker.h"
#include "ut_op_common.h"
#include "log/log.h"

class ExtendConv2DInferDataTypeTest : public testing::Test {};

static gert::InferDataTypeContextFaker BuildExtendConv2DInferDataTypeFaker(int64_t dtype0, int64_t dtype1,
                                                                           ge::DataType xDtype = ge::DT_INT8)
{
    ge::DataType y0Dtype = ge::DT_UNDEFINED;
    ge::DataType y1Dtype = ge::DT_UNDEFINED;
    return gert::InferDataTypeContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1})
        .NodeInputTd(0, ge::DT_INT8, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
        .NodeInputTd(1, ge::DT_INT8, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_RESERVED)
        .NodeAttrs({
            {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"enable_relu0", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"enable_relu1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"dual_output", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"dtype0", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype0)},
            {"dtype1", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype1)},
        })
        .InputDataTypes({&xDtype})
        .OutputDataTypes({&y0Dtype, &y1Dtype});
}

TEST_F(ExtendConv2DInferDataTypeTest, InferDtypeUndefinedFallbackToInput)
{
    auto holder = BuildExtendConv2DInferDataTypeFaker(-1, -1).Build();
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ExtendConv2D")->infer_datatype;
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT8);
}

TEST_F(ExtendConv2DInferDataTypeTest, InferDtypeDefined)
{
    auto holder = BuildExtendConv2DInferDataTypeFaker(2, 0).Build();
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ExtendConv2D")->infer_datatype;
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

TEST_F(ExtendConv2DInferDataTypeTest, InferDtypeMixed)
{
    auto holder = BuildExtendConv2DInferDataTypeFaker(-1, 1).Build();
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ExtendConv2D")->infer_datatype;
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT16);
}

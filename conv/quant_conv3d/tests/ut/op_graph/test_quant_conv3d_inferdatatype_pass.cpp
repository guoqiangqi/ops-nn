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
 * \file test_quant_conv3d_inferdatatype_pass.cpp
 * \brief
 */
#include <vector>
#include "gtest/gtest.h"
#include "kernel_run_context_faker.h"
#include "ut_op_common.h"
#include "log/log.h"

class QuantConv3DInferDataTypeTest : public testing::Test {};

static gert::InferDataTypeContextFaker BuildQuantConv3DInferDataTypeFaker(int64_t dtype)
{
    return gert::InferDataTypeContextFaker()
        .NodeIoNum(2, 1)
        .IrInstanceNum({1, 1})
        .NodeInputTd(0, ge::DT_INT8, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
        .NodeInputTd(1, ge::DT_INT8, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
        .NodeAttrs({
            {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype)},
            {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1, 1})},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
        });
}

TEST_F(QuantConv3DInferDataTypeTest, InferDtypeFloat)
{
    auto holder = BuildQuantConv3DInferDataTypeFaker(0).Build();
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantConv3D")->infer_datatype;
    ASSERT_EQ(inferDtypeFunc(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST_F(QuantConv3DInferDataTypeTest, InferDtypeFloat16)
{
    auto holder = BuildQuantConv3DInferDataTypeFaker(1).Build();
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantConv3D")->infer_datatype;
    ASSERT_EQ(inferDtypeFunc(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(QuantConv3DInferDataTypeTest, InferDtypeBf16)
{
    auto holder = BuildQuantConv3DInferDataTypeFaker(27).Build();
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantConv3D")->infer_datatype;
    ASSERT_EQ(inferDtypeFunc(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(0), ge::DT_BF16);
}

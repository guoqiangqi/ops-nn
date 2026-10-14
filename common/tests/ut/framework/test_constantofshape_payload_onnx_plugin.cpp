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
#include "../../../src/framework/constantofshape_onnx_plugin.cpp"

namespace {
void ExpectEmptyPayload(const char* attributes, ge::DataType dtype)
{
    ge::Operator source("source", "TestOp");
    source.SetAttr("attribute", ge::AscendString(attributes));
    ge::Operator destination("destination", "TestOp");
    EXPECT_EQ(domi::ParseParamsConstantOfShape(source, destination), domi::SUCCESS);
    ge::Tensor value;
    ASSERT_EQ(destination.GetAttr("value", value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value.GetTensorDesc().GetDataType(), dtype);
    EXPECT_EQ(value.GetSize(), 0U);
}
}

TEST(OnnxConstantOfShapePayloadPluginTest, EmptyFloatDataStaysEmpty)
{
    ExpectEmptyPayload(R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"float_data":[]}}]})", ge::DT_FLOAT);
}

TEST(OnnxConstantOfShapePayloadPluginTest, UnsupportedTypedUint8DataStaysEmpty)
{
    ExpectEmptyPayload(R"({"attribute":[{"name":"value","type":4,"t":{"data_type":2,"int32_data":[7]}}]})", ge::DT_UINT8);
}

TEST(OnnxConstantOfShapePayloadPluginTest, OriginalNullBfloat16ConstructorHasNoPayload)
{
    ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_NCHW, ge::DT_BF16);
    // Original ParseTensorValue returns nullptr for BF16 when raw_data is absent.
    const ge::Tensor original_value(desc, nullptr, 2);
    EXPECT_EQ(original_value.GetSize(), 0U);
}

namespace {
template <typename T>
void ExpectRawPayload(const char* attributes, ge::DataType dtype, T expected)
{
    ge::Operator source("source", "TestOp");
    source.SetAttr("attribute", ge::AscendString(attributes));
    ge::Operator destination("destination", "TestOp");
    ASSERT_EQ(domi::ParseParamsConstantOfShape(source, destination), domi::SUCCESS);
    ge::Tensor value;
    ASSERT_EQ(destination.GetAttr("value", value), ge::GRAPH_SUCCESS);
    ASSERT_EQ(value.GetTensorDesc().GetDataType(), dtype);
    ASSERT_EQ(value.GetSize(), sizeof(T));
    T actual{};
    std::memcpy(&actual, value.GetData(), sizeof(T));
    EXPECT_EQ(actual, expected);
}
}

TEST(OnnxConstantOfShapePayloadPluginTest, ActualAtcOctalFloatBytes)
{
    ExpectRawPayload(R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"raw_data":"\\000\\000`@"}}]})", ge::DT_FLOAT, 3.5F);
}

TEST(OnnxConstantOfShapePayloadPluginTest, ActualAtcOctalInt64Bytes)
{
    ExpectRawPayload(R"({"attribute":[{"name":"value","type":4,"t":{"data_type":7,"raw_data":"\\371\\377\\377\\377\\377\\377\\377\\377"}}]})", ge::DT_INT64, int64_t{-7});
}

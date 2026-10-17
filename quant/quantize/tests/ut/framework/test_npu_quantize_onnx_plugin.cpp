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

#include <string>

#include "../../../framework/npu_quantize_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis 透传，dtype=2 映射为 "torch.qint8"
TEST(OnnxNpuQuantizePluginTest, ParseAxisAndDtypeQint8)
{
    ge::Operator op_src =
        CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"dtype","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    int32_t axis = -100;
    std::string dtype;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 1);
    EXPECT_EQ(dtype, "torch.qint8");
}

// 场景1：正常解析——dtype=3 映射为 "torch.qint32"
TEST(OnnxNpuQuantizePluginTest, DtypeInt32Mapping)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    std::string dtype;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, "torch.qint32");
}

// 场景4：边界——dtype 其它值（7）与 i 键缺省（proto3 零值 → 0）都落 else 分支 → "torch.quint8"
TEST(OnnxNpuQuantizePluginTest, DtypeFallbackQuint8)
{
    ge::Operator op_dest = CreateOperator("npu_quantize");
    std::string dtype;

    ge::Operator op_src_unknown = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":7}]})");
    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src_unknown, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, "torch.quint8");

    ge::Operator op_src_omitted = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2}]})");
    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src_omitted, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, "torch.quint8");
}

// 场景4：proto3 省略零值——axis 存在但 i 键缺省 → axis=0 且写出属性
TEST(OnnxNpuQuantizePluginTest, AxisZeroWhenIMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    int32_t axis = -100;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
}

// 场景1：正常解析——axis 负值原样透传
TEST(OnnxNpuQuantizePluginTest, NegativeAxisPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-2}]})");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    int32_t axis = 0;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -2);
}

// 场景4：边界——type 不是 INT 的属性按缺失处理（不写属性）
TEST(OnnxNpuQuantizePluginTest, TypeMismatchIgnored)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":1,"f":"1"},{"name":"dtype","type":3,"s":"2"}]})");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    int32_t axis = -100;
    std::string dtype;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_FAILED);
}

// 场景4：边界——同名属性重复出现，后出现者生效
TEST(OnnxNpuQuantizePluginTest, DuplicateAttrsLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"axis","type":2,"i":2},
             {"name":"dtype","type":2,"i":3},{"name":"dtype","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    int32_t axis = -100;
    std::string dtype;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 2);
    EXPECT_EQ(dtype, "torch.qint8");
}

// 场景2：无 attribute 键 → SUCCESS，不写 axis/dtype
TEST(OnnxNpuQuantizePluginTest, NoAttributeKeyNotWritten)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    int32_t axis = -100;
    std::string dtype;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_FAILED);
}

// 场景3：失败分支——非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxNpuQuantizePluginTest, InvalidJsonFails)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":)");
    ge::Operator op_dest = CreateOperator("npu_quantize");
    int32_t axis = -100;

    EXPECT_EQ(domi::ParseParamsNpuQuantize(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

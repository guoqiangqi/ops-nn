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

#include <cstdint>
#include <cstring>
#include <string>

#include "../../../framework/compress_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

// 读取标量张量内的 int32 数值：GE 的 SetAttr/GetAttr 往返保留张量数据，GetData() 可直接读回
int32_t ReadScalarInt32(const ge::Tensor& tensor)
{
    const void* data = tensor.GetData();
    if (data == nullptr) {
        ADD_FAILURE() << "tensor data is null";
        return 0;
    }
    int32_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

// 断言 axis_value 为标量 int32 张量，并校验 axis 数值（memcpy 读回）
void ExpectAxisValue(const ge::Operator& op_dest, int32_t expected_axis)
{
    ge::Tensor scalar_axis;
    ASSERT_EQ(op_dest.GetAttr("axis_value", scalar_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(scalar_axis.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(scalar_axis.GetSize(), sizeof(int32_t));
    EXPECT_EQ(ReadScalarInt32(scalar_axis), expected_axis);
}
} // namespace

// 场景1：正常解析——axis=1（type=INT）生效：axis_value 为标量 int32 张量且 need_flatten=0
TEST(OnnxCompressPluginTest, ParseAxisPositive)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    ExpectAxisValue(op_dest, 1);
    ExpectInt32Attr(op_dest, "need_flatten", 0);
}

// 场景1：axis 为负值（ONNX 允许，如 -1）——按原值透传，不做归一化，同样置 need_flatten=0
TEST(OnnxCompressPluginTest, ParseNegativeAxisPassThrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    ExpectAxisValue(op_dest, -1);
    ExpectInt32Attr(op_dest, "need_flatten", 0);
}

// 场景4：axis 属性存在但省略 i 键（proto3 省略值为 0 的标量）——按 0 取值，但
// need_flatten 仍置 0（判定依据是"属性存在"，不是取值）
TEST(OnnxCompressPluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    ExpectAxisValue(op_dest, 0);
    ExpectInt32Attr(op_dest, "need_flatten", 0);
}

// 场景2：axis 缺失（attribute 为空数组）——使用默认值 axis_val=0、need_flatten=1，返回 SUCCESS
TEST(OnnxCompressPluginTest, UseDefaultWhenAxisMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "need_flatten", 1);
    ExpectAxisValue(op_dest, 0);
}

// 场景2：无 attribute 键（op_src 未携带属性）——迁移前对无属性空节点同样 SUCCESS + 默认值
TEST(OnnxCompressPluginTest, UseDefaultWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "need_flatten", 1);
    ExpectAxisValue(op_dest, 0);
}

// 场景4：axis 的 type 不是 INT（误标为 FLOAT，且误带 i=7）——按缺失处理，保持默认值
// （need_flatten=1、axis_val=0），不得因为属性名匹配就置 need_flatten=0 / 取 i=7
TEST(OnnxCompressPluginTest, IgnoreAxisWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"3.0","i":7}]})");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "need_flatten", 1);
    ExpectAxisValue(op_dest, 0);
}

// 场景4：同名 axis 属性重复出现——迁移前 for 循环无 break，后者覆盖前者（取 2），
// 且无关属性（名不匹配）被忽略、不影响结果
TEST(OnnxCompressPluginTest, LastAxisWinsWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"batch_dims","type":2,"i":9},)"
                                               R"({"name":"axis","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    ExpectAxisValue(op_dest, 2);
    ExpectInt32Attr(op_dest, "need_flatten", 0);
}

// 场景1：name（取 op_src 节点名）与 original_type（恒定 "ai.onnx::11::Compress"）逐属性校验
TEST(OnnxCompressPluginTest, ParseNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("compress");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Compress");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3); // 固定注册 3 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxCompressPluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::FAILED);
    // 注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3/4：JSON 语法合法但 i 字段类型非法（i 为字符串，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxCompressPluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"1"}]})");
    ge::Operator op_dest = CreateOperator("compress");

    EXPECT_EQ(domi::parseParamsCompress(op_src, op_dest), domi::FAILED);
}

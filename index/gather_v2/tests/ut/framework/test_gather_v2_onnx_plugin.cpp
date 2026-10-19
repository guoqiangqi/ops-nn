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

#include "../../../framework/gather_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("gather_src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 读取张量内的 int32 数值：GE 的 SetAttr/GetAttr 往返保留张量数据，GetData() 可直接读回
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

// 断言 constant_values 为标量 int32 张量，并校验 axis 数值（memcpy 读回）
void ExpectAxisScalar(const ge::Operator& op_dest, int32_t expected_axis)
{
    ge::Tensor scalar_axis;
    ASSERT_EQ(op_dest.GetAttr("constant_values", scalar_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(scalar_axis.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(scalar_axis.GetSize(), sizeof(int32_t));
    EXPECT_EQ(ReadScalarInt32(scalar_axis), expected_axis);
}
} // namespace

// 场景1：正常解析——axis=1 写入 constant_values 标量 int32 张量
TEST(OnnxGatherV2PluginTest, ParseAxisPositive)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    ExpectAxisScalar(op_dest, 1);
}

// 场景1：负 axis 原值透传——迁移前不做归一化（归一化由内部算子 GatherV2 处理）
TEST(OnnxGatherV2PluginTest, ParseNegativeAxisPassThrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    ExpectAxisScalar(op_dest, -1);
}

// 场景4：axis 存在但省略 i 字段（proto3 零值省略）——按 0 处理，与 attr.i() 缺省语义一致
TEST(OnnxGatherV2PluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    ExpectAxisScalar(op_dest, 0);
}

// 场景2：axis 缺失（attribute 为空数组）——使用默认值 0，返回 SUCCESS
TEST(OnnxGatherV2PluginTest, UseDefaultAxisWhenAxisMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    ExpectAxisScalar(op_dest, 0);
}

// 场景2：无 attribute 键（op_src 未携带属性）——迁移前对无属性空节点同样 SUCCESS + 默认值 0
TEST(OnnxGatherV2PluginTest, UseDefaultAxisWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("gather_src");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    ExpectAxisScalar(op_dest, 0);
}

// 场景4：axis 的 type 不是 INT（误标为 FLOAT）——按缺失处理，取默认值 0；
// 属性中虽误带 i=7，迁移前 type 校验不通过即忽略，迁移后必须同样忽略
TEST(OnnxGatherV2PluginTest, IgnoreAxisWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"3.0","i":7}]})");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    ExpectAxisScalar(op_dest, 0);
}

// 场景1：非 axis 属性（batch_dims 等）被忽略——axis 保持默认值 0，返回 SUCCESS
TEST(OnnxGatherV2PluginTest, IgnoreNonAxisAttribute)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"batch_dims","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    ExpectAxisScalar(op_dest, 0);
}

// 场景1：name（取 op_src 节点名）与 original_type（恒定 "ai.onnx::11::Gather"）逐属性校验
TEST(OnnxGatherV2PluginTest, ParseNodeNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("gather");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "gather_src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Gather");
    ExpectAxisScalar(op_dest, 2);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2); // 固定注册 2 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxGatherV2PluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::FAILED);
    // 注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3/4：JSON 语法合法但字段类型非法（i 为字符串，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxGatherV2PluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"1"}]})");
    ge::Operator op_dest = CreateOperator("gather");

    EXPECT_EQ(domi::ParseParamsGather(op_src, op_dest), domi::FAILED);
}

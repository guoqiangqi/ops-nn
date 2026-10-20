/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 用例说明：AdaptiveMaxPool2d onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：pooling/adaptive_max_pool2d/framework/adaptive_max_pool2d_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsAdaptiveMaxPool2d，迁移后保持同名、签名改为
 * ParseParamsAdaptiveMaxPool2d(const ge::Operator&, ge::Operator&)，UT 直接调用后者）。
 * 建议放置：pooling/adaptive_max_pool2d/tests/ut/framework/test_adaptive_max_pool2d_onnx_plugin.cpp，
 * include 路径为 "../../../framework/adaptive_max_pool2d_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsAdaptiveMaxPool2d）：
 *   - 属性 output_size：仅 type==INTS(7) 才命中；命中即 set_output_size_flag=true（无论长度是否
 *     合法）；长度恰为 2 时元素按序 push_back（int64→int 截断）进 std::vector<int>，长度非 2
 *     只打日志不追加；同名属性重复出现时**追加而非覆盖**；
 *   - flag 为真 → SetAttr("output_size", std::vector<int>)；为假 → **不写任何属性**，仍返回 SUCCESS；
 *   - 非法 attribute JSON → FAILED；
 *   - 迁移前日志文案为 "onnx AdaptiveMaxPool2d op has no output_size attr."（与 AdaptiveAvgPool2d
 *     不同名），注册的 OriginOpType 还包含 aten::adaptive_max_pool2d（注册块不可丢）；
 *   - 不读取算子输入，不注册 DynamicInput/OutputRegister（本插件没有 Indices 第二输出的校验分支）。
 * 覆盖边界说明：迁移前 `dynamic_cast 失败 → FAILED` 分支在解耦后的签名下不可能触发，不覆盖；
 * 属性在但 type 误标按"缺失"处理（见 TypeMismatch 用例）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../framework/adaptive_max_pool2d_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectOutputSizeAttr(const ge::Operator& op_dest, const std::vector<int>& expect)
{
    std::vector<int> value;
    ASSERT_EQ(op_dest.GetAttr("output_size", value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectOutputSizeNotWritten(const ge::Operator& op_dest)
{
    std::vector<int> value;
    EXPECT_EQ(op_dest.GetAttr("output_size", value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——output_size=[5,2] 写入 int32 向量
TEST(OnnxAdaptiveMaxPool2dPluginTest, ParseOutputSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[5,2]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {5, 2});
}

// 场景1：非方输出与多元素列表变体——[7,3] 原样写出
TEST(OnnxAdaptiveMaxPool2dPluginTest, ParseNonSquareOutputSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[7,3]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {7, 3});
}

// 场景1：负值原样透传（迁移前不做合法性校验）
TEST(OnnxAdaptiveMaxPool2dPluginTest, ParseNegativeValues)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[-2,-7]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {-2, -7});
}

// 场景4：proto3 零值/截断边界——ints 元素按 int64 读出后截断为 int（4294967296 → 0）
TEST(OnnxAdaptiveMaxPool2dPluginTest, ParseValuesTruncatedToInt32)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"output_size","type":7,"ints":[4294967296,2]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {0, 2});
}

// 场景4：长度非 2——命中属性但元素不追加，写出空向量；返回 SUCCESS
TEST(OnnxAdaptiveMaxPool2dPluginTest, ParseOutputSizeWithInvalidLengthWritesEmptyVector)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[3]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"output_size","type":7,"ints":[1,2,3,4]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
}

// 场景4：空列表——ints 键缺省等价空列表：命中属性，写出空向量（不是不写出）
TEST(OnnxAdaptiveMaxPool2dPluginTest, ParseEmptyIntsListWritesEmptyVector)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7}]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
}

// 场景2：使用默认行为——空数组 / 无 attribute 键 / attribute 非数组：均 SUCCESS 且不写属性
TEST(OnnxAdaptiveMaxPool2dPluginTest, DoNotWriteAttrWhenOutputSizeMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
    {
        ge::Operator op_src = CreateOperator("src"); // 完全无 "attribute" 键
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        op_src.SetAttr("attribute", ge::AscendString(R"({"attribute":42})"));
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
}

// 场景4：type 不符按"属性缺失"处理——type=2（带 i）/ type=6（FLOATS，带 floats）都不命中
TEST(OnnxAdaptiveMaxPool2dPluginTest, IgnoreOutputSizeWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":2,"i":4}]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"output_size","type":6,"floats":[4.0,4.0]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
}

// 场景4：同名属性重复出现——追加而非覆盖，两个合法属性累加为 4 元素
TEST(OnnxAdaptiveMaxPool2dPluginTest, AccumulateDuplicateOutputSizeAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[1,1]},)"
                                               R"({"name":"output_size","type":7,"ints":[9,9]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {1, 1, 9, 9});
}

// 场景1/4：无关属性被忽略——alpha 不产生任何属性输出
TEST(OnnxAdaptiveMaxPool2dPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
    float alpha = 0.0f;

    EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeNotWritten(op_dest);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON——截断语法错误、ints 元素为字符串（nlohmann 类型异常）→ FAILED
TEST(OnnxAdaptiveMaxPool2dPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size")");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"output_size","type":7,"ints":["3","3"]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_max_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveMaxPool2d(op_src, op_dest), domi::FAILED);
    }
}

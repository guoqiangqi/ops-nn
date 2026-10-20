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
 * 用例说明：AdaptiveAvgPool2d onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：pooling/adaptive_avg_pool2d/framework/adaptive_average_pool2d_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsAdaptiveAvgPool2d，迁移后保持同名、签名改为
 * ParseParamsAdaptiveAvgPool2d(const ge::Operator&, ge::Operator&)，UT 直接调用后者）。
 * 建议放置：pooling/adaptive_avg_pool2d/tests/ut/framework/test_adaptive_average_pool2d_onnx_plugin.cpp，
 * include 路径为 "../../../framework/adaptive_average_pool2d_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsAdaptiveAvgPool2d）：
 *   - 属性 output_size：仅 type==INTS(7) 才命中；命中即 set_output_size_flag=true（无论长度是否
 *     合法）；长度恰为 2 时元素按序 push_back（int64→int 截断）进 std::vector<int>，长度非 2
 *     只打日志不追加；同名属性重复出现时**追加而非覆盖**（可累加出长度 >2 的向量）；
 *   - flag 为真 → SetAttr("output_size", std::vector<int>)；为假（无 attribute 键 / 空数组 /
 *     属性缺失 / type 不符）→ **不写任何属性**，仍返回 SUCCESS（output_size 缺失不是失败分支）；
 *   - 非法 attribute JSON（语法错误，或 ints 元素非数字触发 nlohmann 异常）→ FAILED；
 *   - 不读取算子输入，不注册 DynamicInput/OutputRegister。
 * 覆盖边界说明：迁移前 `dynamic_cast 失败 → FAILED` 分支在解耦后的签名下不可能触发，不覆盖；
 * 属性在但 type 误标（如 type=2 只带 i、type=1 只带 f）按"缺失"处理，不落输入值（见 TypeMismatch 用例）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../framework/adaptive_average_pool2d_onnx_plugin.cpp"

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

// 场景1：正常解析——output_size=[2,3] 写入 int32 向量
TEST(OnnxAdaptiveAvgPool2dPluginTest, ParseOutputSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[2,3]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {2, 3});
}

// 场景1：负值与零值原样透传（迁移前对 output_size 取值不做任何合法性校验）
TEST(OnnxAdaptiveAvgPool2dPluginTest, ParseNegativeAndZeroValues)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[-1,0]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {-1, 0});
}

// 场景4：proto3 零值/截断边界——ints 元素按 int64 读出后截断为 int（4294967296 → 0）
TEST(OnnxAdaptiveAvgPool2dPluginTest, ParseValuesTruncatedToInt32)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"output_size","type":7,"ints":[4294967296,2]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {0, 2});
}

// 场景4：长度非 2——命中属性（flag 置真）但元素不追加，写出空向量；不报错、返回 SUCCESS
TEST(OnnxAdaptiveAvgPool2dPluginTest, ParseOutputSizeWithInvalidLengthWritesEmptyVector)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[2]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[1,2,3]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
}

// 场景4：空列表——ints 键缺省（proto3 省略空 repeated 字段）等价于空列表：命中属性，
// 写出空向量（**不是**不写出）
TEST(OnnxAdaptiveAvgPool2dPluginTest, ParseEmptyIntsListWritesEmptyVector)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7}]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeAttr(op_dest, {});
    }
}

// 场景2：使用默认行为——attribute 为空数组 / 无 attribute 键 / attribute 非数组：
// 均返回 SUCCESS 且**不写** output_size 属性（该插件无内置默认值）
TEST(OnnxAdaptiveAvgPool2dPluginTest, DoNotWriteAttrWhenOutputSizeMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
    {
        ge::Operator op_src = CreateOperator("src"); // 完全无 "attribute" 键
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
}

// 场景4：type 不符按"属性缺失"处理——type=2（INT，带 i）/ type=1（FLOAT，带 f）都不命中，
// 不写出 output_size，返回 SUCCESS
TEST(OnnxAdaptiveAvgPool2dPluginTest, IgnoreOutputSizeWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":2,"i":2}]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":1,"f":"2.0"}]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
        ExpectOutputSizeNotWritten(op_dest);
    }
}

// 场景4：同名属性重复出现——迁移前为 push_back **追加**（不是覆盖），两个合法属性累加为 4 元素
TEST(OnnxAdaptiveAvgPool2dPluginTest, AccumulateDuplicateOutputSizeAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[2,3]},)"
                                               R"({"name":"output_size","type":7,"ints":[4,5]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {2, 3, 4, 5});
}

// 场景4：先非法长度后合法长度——追加而非覆盖，最终只含合法长度的元素
TEST(OnnxAdaptiveAvgPool2dPluginTest, InvalidLengthThenValidAppendsOnlyValid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[7]},)"
                                               R"({"name":"output_size","type":7,"ints":[8,9]}]})");
    ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");

    EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeAttr(op_dest, {8, 9});
}

// 场景1/4：无关属性被忽略且不写出——alpha 不产生任何属性输出
TEST(OnnxAdaptiveAvgPool2dPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
    float alpha = 0.0f;

    EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::SUCCESS);
    ExpectOutputSizeNotWritten(op_dest);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON——截断语法错误、ints 元素为字符串（nlohmann 类型异常）→ FAILED
TEST(OnnxAdaptiveAvgPool2dPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"output_size","type":7,"ints":[2,3})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"output_size","type":7,"ints":["2","3"]}]})");
        ge::Operator op_dest = CreateOperator("adaptive_avg_pool2d");
        EXPECT_EQ(domi::ParseParamsAdaptiveAvgPool2d(op_src, op_dest), domi::FAILED);
    }
}

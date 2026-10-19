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
#include <string>

#include "../../../src/framework/moving_sum_with_sigmoid_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// 把一个 JSON 字符串塞进 op_src 的 "attribute" 属性（模拟 GE 传给插件的解耦后形态）
ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 int64_t、数值等于 expect
void ExpectInt64Attr(const ge::Operator& op_dest, const char* name, int64_t expect)
{
    int64_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

// 校验 op_dest 上名为 name 的属性不存在（没有匹配属性时不应写任何键）
void ExpectAttrAbsent(const ge::Operator& op_dest, const char* name)
{
    int64_t value = 0;
    EXPECT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——ksize（INT）写出为 int64 属性
TEST(OnnxMovingSumWithSigmoidPluginTest, ParseKsize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ksize","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ksize", 5);
}

// 场景1：ksize 为负值——原样透传，无范围校验
TEST(OnnxMovingSumWithSigmoidPluginTest, ParseNegativeKsize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ksize","type":2,"i":-3}]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ksize", -3);
}

// 场景4：ksize 属性在但 i 键缺省（proto3 省略零值）→ 0，不落回任何默认值
TEST(OnnxMovingSumWithSigmoidPluginTest, KsizeMissingIFieldIsZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ksize","type":2}]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ksize", 0);
}

// 场景4：迁移前对 ksize **没有 type 校验**——属性名为 ksize 但形态是 FLOAT（只有 f 键）时，
// attr.i() 取到 0，迁移后必须同样写 0（不得跳过、不得改读 f）
TEST(OnnxMovingSumWithSigmoidPluginTest, KsizeWithoutTypeCheckReadsIFieldOnly)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ksize","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ksize", 0);
}

// 场景4：同名 ksize 重复出现时后者生效（迁移前逐次 SetAttr、无 break）
TEST(OnnxMovingSumWithSigmoidPluginTest, DuplicateKsizeLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"ksize","type":2,"i":2},{"name":"ksize","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ksize", 7);
}

// 场景2：没有任何 ksize 属性（空数组）——什么都不写，op_dest 上无 "ksize" 键
TEST(OnnxMovingSumWithSigmoidPluginTest, NoKsizeAttrWritesNothing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectAttrAbsent(op_dest, "ksize");
}

// 场景2：op_src 上没有 "attribute" 键——同样不写 ksize
TEST(OnnxMovingSumWithSigmoidPluginTest, NoAttributeKeyWritesNothing)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectAttrAbsent(op_dest, "ksize");
}

// 场景4：只有一个名字**不同**的属性（k_size）——不写 ksize（属性名精确匹配）
TEST(OnnxMovingSumWithSigmoidPluginTest, DifferentAttrNameWritesNothing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k_size","type":2,"i":9}]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectAttrAbsent(op_dest, "ksize");
}

// 场景4：attribute 非数组（对象形态）——按无属性处理，不写 ksize
TEST(OnnxMovingSumWithSigmoidPluginTest, NonArrayAttributeWritesNothing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"ksize","type":2,"i":5}})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectAttrAbsent(op_dest, "ksize");
}

// 场景3：非法 attribute JSON → FAILED（迁移后显式新增的失败分支）
TEST(OnnxMovingSumWithSigmoidPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ksize","type":2,"i":5})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::FAILED);
}

// 场景3：属性对象缺少 "name" 键（value("name","") 取到空串，不匹配 ksize）——不写 ksize，SUCCESS；
// tooltip：迁移前 attribute 必带 name，此例覆盖解耦后 JSON 形态的缺键边界
TEST(OnnxMovingSumWithSigmoidPluginTest, MissingNameKeyWritesNothing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("moving_sum_with_sigmoid");

    EXPECT_EQ(domi::ParseParamsMovingSumWithSigmoid(op_src, op_dest), domi::SUCCESS);
    ExpectAttrAbsent(op_dest, "ksize");
}

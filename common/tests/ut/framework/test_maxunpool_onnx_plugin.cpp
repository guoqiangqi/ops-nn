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
 * 用例说明：MaxUnpool onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/maxunpool_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsMaxUnpool，迁移后保持同名，UT 直接调用
 * domi::ParseParamsMaxUnpool(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_maxunpool_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/maxunpool_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsMaxUnpool）：
 *   - 先无条件 SetAttr("original_type", "ai.onnx::11::MaxUnpool")——在 kernel_shape 校验**之前**
 *     执行，故 FAILED 路径上该属性也已写出（顺序可观测，见 ReturnFailed 用例）；
 *   - n = node->input_size() → 迁移后 op_src.GetInputsSize()，写出 SetAttr("num", n)（**int32**）；
 *   - 属性 kernel_shape / pads / strides（各自要求 type==INTS(7)，type 不符按缺失处理）：
 *     元素按序 push_back（int64→int 截断），**列表原样透传**（不做 ONNX [begin...,end...]
 *     交错重排，也不补元素）；同名属性重复出现**追加而非覆盖**；
 *   - kernel_shape 为必选：缺失 / 空列表 / type 不符 → FAILED（此时仅 original_type 已写出，
 *     num/kernel_shape/pads/strides/name 均未写）；
 *   - pads 缺省 → pads.resize(kernel_shape.size() * 2, 0)；strides 缺省 →
 *     strides.resize(kernel_shape.size(), 1)（默认长度与 kernel_shape 长度联动）；
 *   - 写出属性：num(int32)、kernel_shape/pads/strides(vector<int32>)、name（迁移前 node->name() →
 *     迁移后 GetOpName(op_src)，string）；
 *   - 非法 attribute JSON（语法错误或 ints 元素非数字触发 nlohmann 异常）→ FAILED；
 *   - DynamicInputRegister("x", n) / DynamicOutputRegister("y", 1)：UT 以 op_dest.GetDynamicInputNum("x")/
 *     GetDynamicOutputNum("y") 断言注册结果（n 即写入 num 属性的输入个数）。
 * 覆盖边界说明：迁移前 `reinterpret_cast 得空指针 → FAILED` 分支在解耦后消失；ParseOpToGraphFn
 * 拆图函数不在本次迁移范围，不覆盖。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/maxunpool_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectIntVecAttr(const ge::Operator& op_dest, const char* name, const std::vector<int>& expect)
{
    std::vector<int> value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectStringAttr(const ge::Operator& op_dest, const char* name, const std::string& expect)
{
    std::string value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：全属性正常解析——kernel_shape/pads/strides 原样透传（不重排、不补元素），
// num 取自输入个数，name 取自 op_src 名字
TEST(OnnxMaxUnpoolPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4]},)"
                                               R"({"name":"strides","type":7,"ints":[2,3]}]})");
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("maxunpool");

    EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
    ExpectIntVecAttr(op_dest, "kernel_shape", {2, 2});
    ExpectIntVecAttr(op_dest, "pads", {1, 2, 3, 4});
    ExpectIntVecAttr(op_dest, "strides", {2, 3});
    ExpectInt32Attr(op_dest, "num", 2);
    ExpectStringAttr(op_dest, "name", "src");
    ExpectStringAttr(op_dest, "original_type", "ai.onnx::11::MaxUnpool");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景2：默认值——pads/strides 缺失时按 kernel_shape 长度联动补默认（pads 补 2*len 个 0、
// strides 补 len 个 1），num 缺省输入个数为 0
TEST(OnnxMaxUnpoolPluginTest, UseDefaultPadsAndStridesWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,3]}]})");
    ge::Operator op_dest = CreateOperator("maxunpool");

    EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
    ExpectIntVecAttr(op_dest, "kernel_shape", {2, 3});
    ExpectIntVecAttr(op_dest, "pads", {0, 0, 0, 0});
    ExpectIntVecAttr(op_dest, "strides", {1, 1});
    ExpectInt32Attr(op_dest, "num", 0);
}

// 场景4：1D kernel_shape 的默认值与高维联动——kernel_shape 长度 1 时 pads 补 {0,0}、strides 补 {1}
TEST(OnnxMaxUnpoolPluginTest, DefaultsFollowKernelShapeLength)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("maxunpool");

    EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
    ExpectIntVecAttr(op_dest, "kernel_shape", {3});
    ExpectIntVecAttr(op_dest, "pads", {0, 0});
    ExpectIntVecAttr(op_dest, "strides", {1});
}

// 场景4：空 pads/strides 列表（proto3 空列表）与缺失等价——走补默认分支
TEST(OnnxMaxUnpoolPluginTest, EmptyListsFallBackToDefaults)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[4,4]},)"
                                               R"({"name":"pads","type":7,"ints":[]},)"
                                               R"({"name":"strides","type":7}]})");
    ge::Operator op_dest = CreateOperator("maxunpool");

    EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
    ExpectIntVecAttr(op_dest, "pads", {0, 0, 0, 0});
    ExpectIntVecAttr(op_dest, "strides", {1, 1});
}

// 场景1/4：num 由输入个数驱动（迁移前 node->input_size()）——2 输入与 3 输入（带 output_shape）分支
TEST(OnnxMaxUnpoolPluginTest, ParseNumFromInputsSize)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]}]})");
        op_src.DynamicInputRegister("x", 3);
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "num", 3);
        EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]}]})");
        op_src.DynamicInputRegister("x", 2);
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "num", 2);
        EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    }
}

// 场景3：kernel_shape 缺失/为空/type 不符 → FAILED；FAILED 路径上 original_type 已写出、
// 其余属性（num/kernel_shape/pads/strides/name）均未写出
TEST(OnnxMaxUnpoolPluginTest, ReturnFailedWhenKernelShapeMissing)
{
    {
        ge::Operator op_src = CreateOperator("src"); // 无 "attribute" 键
        ge::Operator op_dest = CreateOperator("maxunpool");
        int32_t num = -1;
        std::vector<int> vec;
        std::string name, original_type;

        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::FAILED);
        EXPECT_EQ(op_dest.GetAttr("num", num), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetAttr("kernel_shape", vec), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetAttr("pads", vec), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetAttr("strides", vec), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
        EXPECT_EQ(original_type, "ai.onnx::11::MaxUnpool");
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[]}]})");
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":2,"i":2}]})");
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":7,"ints":[1,1,1,1]}]})");
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::FAILED);
    }
}

// 场景4：同名属性重复出现——**追加而非覆盖**；kernel_shape 长度因此翻倍，
// 默认 pads/strides 的长度也随之翻倍（长度联动可观测）
TEST(OnnxMaxUnpoolPluginTest, AccumulateDuplicateAttrsAndDefaultsFollowLength)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3,3]}]})");
    ge::Operator op_dest = CreateOperator("maxunpool");

    EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
    ExpectIntVecAttr(op_dest, "kernel_shape", {2, 2, 3, 3});
    ExpectIntVecAttr(op_dest, "pads", {0, 0, 0, 0, 0, 0, 0, 0});
    ExpectIntVecAttr(op_dest, "strides", {1, 1, 1, 1});
}

// 场景1/4：pads/strides 显式值原样透传（无交错重排、无取反），负数/零也透传
TEST(OnnxMaxUnpoolPluginTest, PadsAndStridesPassthroughWithoutReorder)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4,5,6]},)"
                                               R"({"name":"strides","type":7,"ints":[0,2]}]})");
    ge::Operator op_dest = CreateOperator("maxunpool");

    EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
    ExpectIntVecAttr(op_dest, "kernel_shape", {2, 2});
    ExpectIntVecAttr(op_dest, "pads", {1, 2, 3, 4, 5, 6});
    ExpectIntVecAttr(op_dest, "strides", {0, 2});
}

// 场景1/4：无关属性被忽略——auto_pad 等不写出；attribute 本身也不写出
TEST(OnnxMaxUnpoolPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"auto_pad","type":3,"s":"SAME_UPPER"}]})");
    ge::Operator op_dest = CreateOperator("maxunpool");
    std::string str_value;

    EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("auto_pad", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("attribute", str_value), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON——截断语法错误、ints 元素为字符串（nlohmann 类型异常）→ FAILED
// （kernel_shape 非法的同时 JSON 也非法时，JSON 分支先返回 FAILED）
TEST(OnnxMaxUnpoolPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"kernel_shape","type":7,"ints":["2","2"]}]})");
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2})");
        ge::Operator op_dest = CreateOperator("maxunpool");
        EXPECT_EQ(domi::ParseParamsMaxUnpool(op_src, op_dest), domi::FAILED);
    }
}

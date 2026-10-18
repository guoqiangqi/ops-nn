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
 * 用例说明：GlobalMaxPool onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/global_max_pool_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsGlobalMaxPool，迁移后保持同名，UT 直接调用
 * domi::ParseParamsGlobalMaxPool(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_global_max_pool_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/global_max_pool_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsGlobalMaxPool）：
 *   - 本插件**不读取任何 onnx 属性**：迁移后也不需要解析 "attribute" JSON，因此
 *     "attribute" 非法（甚至不是 JSON）也不影响本算子，恒返回 SUCCESS——UT 专门覆盖这一点；
 *   - DynamicInputRegister("x", input_size)（input_size 来自 op_src.GetInputsSize()）与
 *     DynamicOutputRegister("y", output_size)（对应 op_src.GetOutputsSize()）：UT 以
 *     op_dest.GetDynamicInputNum("x")/GetDynamicOutputNum("y") 断言注册结果；
 *   - SetAttr("name", node->name()) → 迁移后 SetAttr("name", GetOpName(op_src))（string，取自
 *     op_src 名字）；
 *   - SetAttr("original_type", "ai.onnx::11::GlobalMaxPool")（string，恒定值，与 opset 无关）；
 *   - 除上述两个属性外不写任何键；恒返回 SUCCESS，没有失败分支。
 * 覆盖边界说明：迁移前 `dynamic_cast 失败 → FAILED` 分支在解耦后的签名下不可能触发，不覆盖；
 * ParseOpToGraphFn 拆图函数不在本次迁移范围，不覆盖。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/global_max_pool_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& name, const std::string& attrs)
{
    ge::Operator op_src = CreateOperator(name);
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectNameAndOriginalType(const ge::Operator& op_dest, const std::string& expect_name)
{
    std::string name;
    std::string original_type;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, expect_name);
    ASSERT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::GlobalMaxPool");
}
} // namespace

// 场景1：正常解析——无属性输入时写出 name 与 original_type，返回 SUCCESS
TEST(OnnxGlobalMaxPoolPluginTest, ParseWritesNameAndOriginalType)
{
    ge::Operator op_src = CreateOperator("src"); // 无 "attribute" 键
    ge::Operator op_dest = CreateOperator("global_max_pool");

    EXPECT_EQ(domi::ParseParamsGlobalMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
}

// 场景1：name 取自 op_src 名字（迁移前为 node->name()）
TEST(OnnxGlobalMaxPoolPluginTest, ParseNameFollowsOpSrcName)
{
    ge::Operator op_src = CreateOperator("global_max_pool_node");
    ge::Operator op_dest = CreateOperator("global_max_pool");

    EXPECT_EQ(domi::ParseParamsGlobalMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "global_max_pool_node");
}

// 场景4：本插件不解析属性——即使带着正常的 onnx 属性也一律忽略，不写出任何属性值
TEST(OnnxGlobalMaxPoolPluginTest, IgnoreOnnxAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        "src", R"({"attribute":[{"name":"storage_order","type":2,"i":1},{"name":"p","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("global_max_pool");
    int32_t int_value = 0;

    EXPECT_EQ(domi::ParseParamsGlobalMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
    EXPECT_EQ(op_dest.GetAttr("storage_order", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("p", int_value), ge::GRAPH_FAILED);
}

// 场景4（关键差异）：**不做 JSON 解析**——非法 attribute JSON 也必须返回 SUCCESS，
// 这是本插件与其它需要解析属性插件的行为差异
TEST(OnnxGlobalMaxPoolPluginTest, SuccessEvenWhenAttributeJsonInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator("src", "{");
        ge::Operator op_dest = CreateOperator("global_max_pool");
        EXPECT_EQ(domi::ParseParamsGlobalMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectNameAndOriginalType(op_dest, "src");
    }
    {
        ge::Operator op_src = CreateSourceOperator("src", R"(不是 JSON)");
        ge::Operator op_dest = CreateOperator("global_max_pool");
        EXPECT_EQ(domi::ParseParamsGlobalMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectNameAndOriginalType(op_dest, "src");
    }
}

// 场景1/4：属性集合封闭——只写 name / original_type 两个键，不写 attribute/num/axes 等
TEST(OnnxGlobalMaxPoolPluginTest, OnlyNameAndOriginalTypeWritten)
{
    ge::Operator op_src = CreateSourceOperator("src", R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("global_max_pool");
    std::string str_value;
    std::vector<int> vec_value;
    int64_t int_value = 0;

    EXPECT_EQ(domi::ParseParamsGlobalMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
    EXPECT_EQ(op_dest.GetAttr("attribute", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("num", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("axes", vec_value), ge::GRAPH_FAILED);
}

// 场景4：输入个数透传——DynamicInputRegister("x", op_src.GetInputsSize()) 的注册个数随挂载的
// 输入个数变化（0/1/3），输出个数恒为 0（op_src 未挂载输出）
TEST(OnnxGlobalMaxPoolPluginTest, SuccessWithVariousInputsSize)
{
    for (size_t inputs_size : {size_t(0), size_t(1), size_t(3)}) {
        ge::Operator op_src = CreateOperator("src");
        op_src.DynamicInputRegister("x", static_cast<uint32_t>(inputs_size));
        ge::Operator op_dest = CreateOperator("global_max_pool");

        EXPECT_EQ(domi::ParseParamsGlobalMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectNameAndOriginalType(op_dest, "src");
        EXPECT_EQ(op_dest.GetDynamicInputNum("x"), static_cast<int32_t>(inputs_size));
        EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
    }
}

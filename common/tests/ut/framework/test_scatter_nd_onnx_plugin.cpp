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
 * 用例说明：ScatterND onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/scatter_nd_onnx_plugin.cpp（迁移前函数名 ParseParamsScatterND，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsScatterND(const ge::Operator&, ge::Operator&)）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_scatter_nd_onnx_plugin.cpp，include 为
 * "../../../src/framework/scatter_nd_onnx_plugin.cpp"）。
 *
 * 迁移前语义（逐属性核对，迁移后必须一致）：
 *   - reduction（STRING，type=3）：默认值 "none"；命中（名字与类型均匹配）即 reduction = attr.s()；
 *     未命中（缺失 / type 非 STRING / 名字不匹配）保持默认；同名重复时后者覆盖前者
 *     （迁移前 for 循环无 break）；
 *   - s 键缺省（属性存在但 proto3 省略空串，即显式空串）→ 取 ""，**不落回默认值 "none"**；
 *   - 恒定写出：original_type="ai.onnx::16::ScatterND"（字符串）、
 *     name=GetOpName(op_src)（迁移前 node->name()，类型均为 std::string）；
 *     恒定调用 DynamicInputRegister("data"/"indices"/"updates", 1) 与
 *     DynamicOutputRegister("y", 1)（固定常量注册：3 个输入 data/indices/updates + 1 个输出 y，
 *     先于属性解析，成功与失败路径均生效，UT 断言）；
 *   - 无 attribute 键 / 空数组 / 属性名不匹配：SUCCESS + 默认值 "none"；
 *   - 非法 attribute JSON（语法错误，或 s 字段类型非法触发 nlohmann 异常）→ FAILED。
 * 覆盖范围与限制（如实说明）：
 *   - reduction 的**取值合法性校验**（"mul" 与未知 mode 返回 FAILED）在拆图函数
 *     ParseOpToGraphScatterND 中，不在本次迁移范围（任务书 2.2 第 3 条），本 UT 不覆盖；
 *   - 迁移前用 reinterpret_cast 转换 op_src，node == nullptr 分支解耦后不可能触发；
 *   - 本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc / GetInputsSize）；
 *   - om/gen_model_scatter_nd.py 以 reduction 缺省（none）/ "add" / "max" 模型验证 reduction
 *     属性解析对输出数值的影响（ScatterND 的 reduction 属性自 opset 16 起提供）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/scatter_nd_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectReductionAttr(const ge::Operator& op_dest, const std::string& expect)
{
    std::string reduction;
    ASSERT_EQ(op_dest.GetAttr("reduction", reduction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(reduction, expect);
}
} // namespace

// 场景1：正常解析——reduction="max"（type=STRING）原样写出
TEST(OnnxScatterNDPluginTest, ParseReductionStringValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"max"}]})");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::SUCCESS);
    ExpectReductionAttr(op_dest, "max");
}

// 场景2：reduction 缺失（空 attribute 数组）——使用默认值 "none"
TEST(OnnxScatterNDPluginTest, UseDefaultReductionWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::SUCCESS);
    ExpectReductionAttr(op_dest, "none");
}

// 场景2：无 attribute 键——使用默认值 "none"
TEST(OnnxScatterNDPluginTest, UseDefaultReductionWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::SUCCESS);
    ExpectReductionAttr(op_dest, "none");
}

// 场景4：reduction 属性存在但省略 s 键（proto3 省略空串）——取 ""，不得回落默认值 "none"
TEST(OnnxScatterNDPluginTest, ParseEmptyReductionWithoutSField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3}]})");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::SUCCESS);
    ExpectReductionAttr(op_dest, "");
}

// 场景4：reduction 的 type 不是 STRING（误标为 INT，且误带 s 键）——按缺失处理，取默认值 "none"
TEST(OnnxScatterNDPluginTest, IgnoreReductionWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":2,"i":1,"s":"add"}]})");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::SUCCESS);
    ExpectReductionAttr(op_dest, "none");
}

// 场景4：同名 reduction 属性重复出现——迁移前 for 循环无 break，后者覆盖前者（取 "min"）；
// 无关属性（名不匹配）被忽略
TEST(OnnxScatterNDPluginTest, LastReductionWinsWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"add"},)"
                                               R"({"name":"axis","type":2,"i":0},)"
                                               R"({"name":"reduction","type":3,"s":"min"}]})");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::SUCCESS);
    ExpectReductionAttr(op_dest, "min");
}

// 场景1：name（取 op_src 节点名）与 original_type（恒定 "ai.onnx::16::ScatterND"）逐属性校验
TEST(OnnxScatterNDPluginTest, ParseNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"add"}]})");
    ge::Operator op_dest = CreateOperator("scatter_nd");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::16::ScatterND");
    EXPECT_EQ(op_dest.GetDynamicInputNum("data"), 1); // 固定注册：3 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicInputNum("indices"), 1);
    EXPECT_EQ(op_dest.GetDynamicInputNum("updates"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxScatterNDPluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::FAILED);
    // 注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("data"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3/4：JSON 语法合法但 s 字段类型非法（s 为数字，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxScatterNDPluginTest, ReturnFailedWhenSFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":123}]})");
    ge::Operator op_dest = CreateOperator("scatter_nd");

    EXPECT_EQ(domi::ParseParamsScatterND(op_src, op_dest), domi::FAILED);
}

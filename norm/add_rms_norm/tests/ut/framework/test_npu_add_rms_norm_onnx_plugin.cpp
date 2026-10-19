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
 * 用例说明：AddRmsNorm（ONNX 侧算子名 NPUAddRmsNorm）onnx 插件 protobuf 解耦迁移的行为契约。
 *
 * 覆盖对象：norm/add_rms_norm/framework/npu_add_rms_norm_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsNpuAddRmsNorm，迁移后保持同名，UT 直接调用
 *   domi::ParseParamsNpuAddRmsNorm(const ge::Operator&, ge::Operator&)）。
 * 建议放置：norm/add_rms_norm/tests/ut/framework/test_npu_add_rms_norm_onnx_plugin.cpp，
 * include 路径为 "../../../framework/npu_add_rms_norm_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsNpuAddRmsNorm）：
 *   - 迁移前实现**不读取任何 protobuf attribute**、不读取任何输入：无条件以 float 局部变量
 *     epsilon = 1e-6 向 op_dest 写属性 epsilon（float），返回 SUCCESS；
 *   - 因此迁移后**不解析 "attribute" JSON**：模型里带不带 attribute、attribute 的 JSON 是否
 *     合法（含语法错误）都不改变结果——迁移前没有属性解析这一步，不存在"非法 JSON → FAILED"
 *     的失败分支，凭空增加该分支会改变可观测语义（本用例显式钉住"非法 JSON 仍 SUCCESS"）；
 *   - 写出的键名/类型固定为 "epsilon" / float（GE 中整型与浮点不可互读：
 *     本用例把 epsilon 读成 float 成功、读成 int32_t 失败，钉住"类型为 float"）；
 *   - 重复调用幂等：op_dest 上已有 epsilon 时被覆盖为 1e-6。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - 本插件不使用 DynamicInputRegister / DynamicOutputRegister。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/npu_add_rms_norm_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// 把一个 JSON 字符串塞进 op_src 的 "attribute" 属性（模拟 GE 传给插件的解耦后形态）
ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 float、数值等于 expect
void ExpectFloatAttr(const ge::Operator& op_dest, const char* name, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——插件无条件写 epsilon=1e-6（float），返回 SUCCESS
TEST(OnnxNpuAddRmsNormPluginTest, ParseConstantEpsilon)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
}

// 场景4：类型边界——epsilon 必须以 float 写出（以 float 可读、以 int32_t 读必须失败）
TEST(OnnxNpuAddRmsNormPluginTest, EpsilonIsWrittenAsFloat)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("add_rms_norm");
    int32_t as_int = 0;

    EXPECT_EQ(domi::ParseParamsNpuAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", as_int), ge::GRAPH_FAILED);
}

// 场景1：模型自带 epsilon 属性也被忽略——迁移前插件不读属性，固定写 1e-6
TEST(OnnxNpuAddRmsNormPluginTest, ModelEpsilonAttrIsIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
}

// 场景3：非法 attribute JSON——迁移前没有属性解析这一步，本插件必须仍返回 SUCCESS 并写常量
// （若迁移后错误地"先解析 JSON、解析失败即 FAILED"，本用例会判错）
TEST(OnnxNpuAddRmsNormPluginTest, InvalidJsonStillSuccess)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
}

// 场景2：op_src 上没有 "attribute" 键——同样 SUCCESS + 常量 1e-6
TEST(OnnxNpuAddRmsNormPluginTest, NoAttributeKeyStillSuccess)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
}

// 场景4：attribute 非数组 / 属性形态异常——均被忽略，仍写常量
TEST(OnnxNpuAddRmsNormPluginTest, MalformedAttributePayloadIsIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"epsilon","type":1,"f":"0.5"}})");
    ge::Operator op_dest = CreateOperator("add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
}

// 场景4：op_dest 上已有 epsilon（int 类型/其它值）时被覆盖为 float 1e-6
TEST(OnnxNpuAddRmsNormPluginTest, OverwritesPreexistingAttr)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("add_rms_norm");
    op_dest.SetAttr("epsilon", 7);

    EXPECT_EQ(domi::ParseParamsNpuAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
}

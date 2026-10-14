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
 * 用例说明：GeGluV2（ONNX 侧算子名 NPUGeglu）onnx 插件 protobuf 解耦迁移的行为契约。
 *
 * 覆盖对象：activation/ge_glu_v2/framework/npu_geglu_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsNpuGeglu，迁移后保持同名，UT 直接调用
 *   domi::ParseParamsNpuGeglu(const ge::Operator&, ge::Operator&)）。
 * 建议放置：activation/ge_glu_v2/tests/ut/framework/test_npu_geglu_onnx_plugin.cpp，
 * include 路径为 "../../../framework/npu_geglu_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsNpuGeglu）：
 *   - 迁移前实现**不读取任何 protobuf attribute**、不读取任何输入：无条件向 op_dest 写两个
 *     int 字面量属性 dim = -1、approximate = 1，返回 SUCCESS；
 *   - 因此迁移后**不解析 "attribute" JSON**：模型里带不带 attribute、attribute 的 JSON 是否
 *     合法（含语法错误）都不改变结果——迁移前没有属性解析这一步，不存在"非法 JSON → FAILED"
 *     的失败分支，凭空增加该分支会改变可观测语义（本用例显式钉住"非法 JSON 仍 SUCCESS"）；
 *   - 写出的键名固定为 "dim" / "approximate"：int 字面量走 int32_t 重载（本用例按 int32_t
 *     读取；GE 中 int32/int64 按数值互读，无需区分位宽）；
 *   - 模型自带的 dim / approximate 属性被完全忽略（固定写 -1 / 1）；
 *   - op_dest 上已有同键时被覆盖。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - 本插件不使用 DynamicInputRegister / DynamicOutputRegister。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/npu_geglu_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// 把一个 JSON 字符串塞进 op_src 的 "attribute" 属性（模拟 GE 传给插件的解耦后形态）
ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 int32_t、数值等于 expect
void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——无条件写常量 dim=-1、approximate=1
TEST(OnnxNpuGegluPluginTest, ParseConstants)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景2：op_src 上没有 "attribute" 键——常量不受影响
TEST(OnnxNpuGegluPluginTest, ConstantsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景1：模型自带 dim/approximate 属性被忽略——迁移前插件不读属性，固定写 -1 / 1
TEST(OnnxNpuGegluPluginTest, ModelAttrsAreIgnored)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dim","type":2,"i":2},{"name":"approximate","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景3：非法 attribute JSON——迁移前没有属性解析这一步，本插件必须仍返回 SUCCESS 并写常量
// （若迁移后错误地"先解析 JSON、解析失败即 FAILED"，本用例会判错）
TEST(OnnxNpuGegluPluginTest, InvalidJsonStillSuccess)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim",)");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景4：attribute 非数组——同样被忽略
TEST(OnnxNpuGegluPluginTest, NonArrayAttributeIsIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"dim":2}})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景4：op_dest 上已有 dim/approximate 时被覆盖为常量 -1 / 1
TEST(OnnxNpuGegluPluginTest, OverwritesPreexistingAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("geglu");
    op_dest.SetAttr("dim", 5);
    op_dest.SetAttr("approximate", 0);

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景1：重复调用幂等（同一插件多次解析结果一致）
TEST(OnnxNpuGegluPluginTest, RepeatedParseIsIdempotent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":9}]})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

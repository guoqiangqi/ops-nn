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
 * 用例说明：GroupNormSilu（ONNX 侧算子名 NPUGroupNormSilu）onnx 插件 protobuf 解耦迁移的行为契约。
 *
 * 覆盖对象：norm/group_norm_silu/framework/npu_group_norm_silu_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsNpuGroupNormSilu，迁移后保持同名，UT 直接调用
 *   domi::ParseParamsNpuGroupNormSilu(const ge::Operator&, ge::Operator&)）。
 * 建议放置：norm/group_norm_silu/tests/ut/framework/test_npu_group_norm_silu_onnx_plugin.cpp，
 * include 路径为 "../../../framework/npu_group_norm_silu_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsNpuGroupNormSilu）：
 *   - 局部变量默认值 int group = 0、float eps = 0.00001（非 protobuf 缺省）；
 *   - 单趟遍历全部属性（无 break，同名后者覆盖）：
 *       name == "group" 或 "num_groups" 且 type == INT(2)  → group = attr.i()
 *       name == "eps" 且 type == FLOAT(1)                   → eps = attr.f()
 *     两支是 else-if：名字是 group/num_groups 但 type 不符时不会落到 eps 分支；
 *   - group 读出后写为 op_dest 属性 **num_groups**（int32，注意改名）；
 *   - "i 键缺省"（proto3 省略零值）= 0；"f 键缺省"= 0.0（迁移前 attr.f() 取到 0.0，
 *     **不得**落回默认 0.00001）；属性缺失 / type 不符才使用默认值；
 *   - 无 range 校验：group 负值、0 原样透传；
 *   - 遍历结束后无条件写 num_groups（int32）与 eps（float），返回 SUCCESS；
 *   - 无 attribute 键 / attribute 非数组 / 空数组：双默认值 0 / 0.00001，SUCCESS；
 *   - 非法 attribute JSON → FAILED；f 承载非法数值字符串 → FAILED（迁移后显式失败分支）。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - 本插件不使用 DynamicInputRegister / DynamicOutputRegister。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/npu_group_norm_silu_onnx_plugin.cpp"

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

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 int32_t、数值等于 expect
void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——group（INT）与 eps（FLOAT，字符串承载）分别写出为 num_groups / eps
TEST(OnnxNpuGroupNormSiluPluginTest, ParseGroupAndEps)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"group","type":2,"i":4},{"name":"eps","type":1,"f":"0.001"}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", 4);
    ExpectFloatAttr(op_dest, "eps", 0.001f);
}

// 场景1：属性别名 num_groups 与 group 等价（迁移前是并列条件）
TEST(OnnxNpuGroupNormSiluPluginTest, ParseNumGroupsAlias)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"num_groups","type":2,"i":8}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", 8);
    ExpectFloatAttr(op_dest, "eps", 0.00001f); // eps 缺失 → 默认 0.00001
}

// 场景1：group 为负值——原样透传，无合法性校验
TEST(OnnxNpuGroupNormSiluPluginTest, ParseNegativeGroup)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"group","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", -1);
}

// 场景4：group 属性在但 i 键缺省（proto3 省略零值）→ 0（与"属性缺失取默认 0"殊途同归）
TEST(OnnxNpuGroupNormSiluPluginTest, GroupMissingIFieldIsZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"group","type":2}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", 0);
}

// 场景4：eps 属性在但 f 键缺省 → 0.0，**不得**落回默认 0.00001
TEST(OnnxNpuGroupNormSiluPluginTest, EpsMissingFKeyIsZeroNotDefault)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"eps","type":1}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "eps", 0.0f);
}

// 场景4：type 不符按缺失处理——group 属性 type=FLOAT 不生效（即使荒唐地带着 i 键），
// eps 属性 type=INT 不生效，双双保留默认值 0 / 0.00001
TEST(OnnxNpuGroupNormSiluPluginTest, TypeMismatchFallsBackToDefaults)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"group","type":1,"f":"3.0","i":5},{"name":"eps","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", 0);
    ExpectFloatAttr(op_dest, "eps", 0.00001f);
}

// 场景4：同名属性重复出现时后者生效（迁移前逐条赋值、无 break；group 与 num_groups 互为别名）
TEST(OnnxNpuGroupNormSiluPluginTest, DuplicateGroupLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"group","type":2,"i":2},{"name":"num_groups","type":2,"i":6}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", 6);
}

// 场景2：空 attribute 数组——双默认值 0 / 0.00001，SUCCESS
TEST(OnnxNpuGroupNormSiluPluginTest, UseDefaultsWhenAttributeEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", 0);
    ExpectFloatAttr(op_dest, "eps", 0.00001f);
}

// 场景2：op_src 上没有 "attribute" 键——同样双默认值
TEST(OnnxNpuGroupNormSiluPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "num_groups", 0);
    ExpectFloatAttr(op_dest, "eps", 0.00001f);
}

// 场景3：非法 attribute JSON → FAILED（迁移后显式新增的失败分支）
TEST(OnnxNpuGroupNormSiluPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"group","type":2,"i":4}])");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::FAILED);
}

// 场景3：eps 的 f 承载非法数值字符串 → StrToFloat 失败 → FAILED
TEST(OnnxNpuGroupNormSiluPluginTest, ReturnFailedWhenEpsStringNotNumeric)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"eps","type":1,"f":"1e"}]})");
    ge::Operator op_dest = CreateOperator("group_norm_silu");

    EXPECT_EQ(domi::ParseParamsNpuGroupNormSilu(op_src, op_dest), domi::FAILED);
}

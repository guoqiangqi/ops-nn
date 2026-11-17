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
 * 用例说明：Gemm onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsGemm(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - transA / transB（INT，非 0 即 true）→ op_dest 属性 transpose_x1 / transpose_x2，默认 false；
 *     transA / transB 互相独立，仅一侧出现时另一侧保持默认 false；
 *   - alpha / beta（FLOAT）→ 同名属性，默认 1.0；仅当 type=FLOAT 时生效（类型不符按缺失处理）；
 *     FLOAT 而 f 字段缺省时按 0.0 取值（proto3 零值省略语义）；
 *   - fixed_shift_value（INT）：取值范围 [34, 43]（含端点），越界时告警并回退默认值 42；
 *   - enable_uncache（INT）→ 同名属性，默认 0（迁移前经 GetEnableUncacheFromNode 读取）；
 *   - name：取自 op_src 的算子名；
 *   - 非法 attribute JSON：返回 FAILED。
 * 说明：迁移前实现还依赖 node->input_size() 做动态输入注册；UT 中的 op_src 未挂载输入，
 * GetInputsSize()=0 与迁移前空 NodeProto 的 input_size()=0 行为一致，本用例只断言属性语义。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：common/tests/ut/framework/test_gemm_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/gemm_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——transA/transB/alpha/beta/fixed_shift_value 全部生效
TEST(OnnxGemmPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"transA","type":2,"i":1},{"name":"transB","type":2,"i":1},)"
        R"({"name":"alpha","type":1,"f":"1.5"},{"name":"beta","type":1,"f":"0.5"},)"
        R"({"name":"fixed_shift_value","type":2,"i":35}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    bool trans_a = false;
    bool trans_b = false;
    float alpha = 0.0f;
    float beta = 0.0f;
    int64_t fixed_shift = 0;
    std::string name;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("transpose_x1", trans_a), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(trans_a);
    EXPECT_EQ(op_dest.GetAttr("transpose_x2", trans_b), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(trans_b);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 1.5f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, 35);
}

// 场景2：全部属性缺失——transA/transB=false、alpha/beta=1.0、fixed_shift_value=42、enable_uncache=0
TEST(OnnxGemmPluginTest, UseDefaultsWhenAttributesMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("gemm");
    bool trans_a = true;
    bool trans_b = true;
    float alpha = 0.0f;
    float beta = 0.0f;
    int64_t fixed_shift = 0;
    int64_t enable_uncache = 1;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("transpose_x1", trans_a), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_a);
    EXPECT_EQ(op_dest.GetAttr("transpose_x2", trans_b), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_b);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, 42);
    EXPECT_EQ(op_dest.GetAttr("enable_uncache", enable_uncache), ge::GRAPH_SUCCESS);
    EXPECT_EQ(enable_uncache, 0);
}

// 场景4：fixed_shift_value 越界（>43）——回退默认值 42，不失败
TEST(OnnxGemmPluginTest, FallbackDefaultWhenFixedShiftValueOutOfRange)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fixed_shift_value","type":2,"i":100}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    int64_t fixed_shift = 0;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, 42);
}

// 场景1：name 属性——取自 op_src 的算子名
TEST(OnnxGemmPluginTest, SetNameFromSourceOperator)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("gemm");
    std::string name;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景1：enable_uncache 存在即生效（无区间校验，区别于 fixed_shift_value）
TEST(OnnxGemmPluginTest, ParseEnableUncache)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"enable_uncache","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    int64_t enable_uncache = 0;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("enable_uncache", enable_uncache), ge::GRAPH_SUCCESS);
    EXPECT_EQ(enable_uncache, 1);
}

// 场景4：fixed_shift_value 下边界——取端点值 34 生效（区间含端点，不触发回退）
TEST(OnnxGemmPluginTest, KeepFixedShiftValueAtLowerBound)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fixed_shift_value","type":2,"i":34}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    int64_t fixed_shift = 0;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, 34);
}

// 场景4：fixed_shift_value 上边界——取端点值 43 生效（区间含端点，不触发回退）
TEST(OnnxGemmPluginTest, KeepFixedShiftValueAtUpperBound)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fixed_shift_value","type":2,"i":43}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    int64_t fixed_shift = 0;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, 43);
}

// 场景4：fixed_shift_value 低于下界（33）——回退默认值 42，不失败
TEST(OnnxGemmPluginTest, FallbackDefaultWhenBelowLowerBound)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fixed_shift_value","type":2,"i":33}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    int64_t fixed_shift = 0;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, 42);
}

// 场景1：transA/transB 互相独立——仅 transA 置位时 transpose_x1=true、transpose_x2 保持默认 false
TEST(OnnxGemmPluginTest, MixedTransposeFlags)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"transA","type":2,"i":1},{"name":"transB","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    bool trans_a = false;
    bool trans_b = true;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("transpose_x1", trans_a), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(trans_a);
    EXPECT_EQ(op_dest.GetAttr("transpose_x2", trans_b), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_b);
}

// 场景4：alpha 类型不符（误标为 INT）——按缺失处理保留默认 1.0；beta 类型正确时正常生效
TEST(OnnxGemmPluginTest, IgnoreAlphaWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":2,"i":5},{"name":"beta","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    float alpha = 0.0f;
    float beta = 0.0f;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.5f);
}

// 场景4：alpha/beta 为 FLOAT 且 f 键缺省（GE 序列化省略值为 0 的标量）——按 0.0 取值，
// 不得落回默认值 1.0（与迁移前 attr.f() 取到 0.0 一致）；两侧互不影响
TEST(OnnxGemmPluginTest, ParseZeroAlphaBetaWhenFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1},{"name":"beta","type":1}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    float alpha = 1.0f;
    float beta = 1.0f;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.0f);

    // 仅 alpha 缺 f 键、beta 带 f 键：alpha=0.0、beta=0.5，验证两侧分支独立
    ge::Operator op_src_mixed = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1},{"name":"beta","type":1,"f":"0.5"}]})");
    ge::Operator op_dest_mixed = CreateOperator("gemm");
    float alpha_mixed = 1.0f;
    float beta_mixed = 0.0f;

    EXPECT_EQ(domi::ParseParamsGemm(op_src_mixed, op_dest_mixed), domi::SUCCESS);
    EXPECT_EQ(op_dest_mixed.GetAttr("alpha", alpha_mixed), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha_mixed, 0.0f);
    EXPECT_EQ(op_dest_mixed.GetAttr("beta", beta_mixed), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta_mixed, 0.5f);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxGemmPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("gemm");

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::FAILED);
}

// 场景2：type 不是 INT、但 JSON 携带 "i" 的属性必须忽略——迁移前只在 type==INT 时生效
TEST(OnnxGemmPluginTest, IgnoreIntAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fixed_shift_value","type":3,"i":35},)"
                                               R"({"name":"enable_uncache","type":3,"i":1}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    int64_t fixed_shift = 0;
    int64_t enable_uncache = 1;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, domi::FIXED_SHIFT_VALUE_DEFAULT);
    EXPECT_EQ(op_dest.GetAttr("enable_uncache", enable_uncache), ge::GRAPH_SUCCESS);
    EXPECT_EQ(enable_uncache, 0);
}

// 场景2：enable_uncache 同名属性重复出现时首个命中者生效（迁移前遍历到即返回）
TEST(OnnxGemmPluginTest, EnableUncacheKeepsFirstMatch)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"enable_uncache","type":2,"i":1},)"
                                               R"({"name":"enable_uncache","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("gemm");
    int64_t enable_uncache = 0;

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("enable_uncache", enable_uncache), ge::GRAPH_SUCCESS);
    EXPECT_EQ(enable_uncache, 1);
}

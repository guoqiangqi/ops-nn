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
 * 用例说明：BasicLSTMInplaceFillWindowCache onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名
 * domi::ParseParamBasicLSTMInplaceFillWindowCache(const ge::Operator&, ge::Operator&)，语义与迁移前一致：
 *   - 第一轮遍历：hidden_size（仅 INT → int64）、activation_alpha/activation_beta（仅 FLOATS →
 *     vector<float>，同名重复 **累加**）、activations（仅 STRINGS → vector<string>，同名重复累加）、
 *     clip（仅 FLOAT → float，f 以字符串承载；f 键缺省 → 0.0 不落回默认值；f 非法 → FAILED）、
 *     direction（仅 STRING → string）、input_forget（仅 INT → int64）；
 *   - 第二轮遍历：quant_scale_x/quant_offset_x/quant_scale_h/quant_offset_h（仅 FLOAT → float，
 *     同 clip 的 f 承载语义）、quant_dtype（仅 INT → int64）、quant_sqrt_mode_x/quant_sqrt_mode_h
 *     （**无 type 校验**，只看 i!=0；i 缺省按 0；置 true 后不再回置 false）；
 *   - quant_sqrt_mode_x/h 两条在每条属性处理后被无条件写出（bool）——属性列表非空即写出，
 *     无 attribute 键/空数组时不写；
 *   - 无"缺属性即失败"分支（该插件迁移前首轮遍历恒 SUCCESS）；
 *   - 非法 attribute JSON → FAILED。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_basic_lstm_inplace_fill_window_cache_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/basic_lstm_inplace_fill_window_cache_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("lstm_cache_src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：标量/字符串属性正常解析（hidden_size/input_forget 为 int64，clip 为 float，direction 为 string）
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, ParseScalarAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2,"i":4},)"
                                               R"({"name":"clip","type":1,"f":"0.5"},)"
                                               R"({"name":"direction","type":3,"s":"bidirectional"},)"
                                               R"({"name":"input_forget","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    int64_t hidden_size = 0;
    float clip = 0.0f;
    std::string direction;
    int64_t input_forget = 0;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 4);
    EXPECT_EQ(op_dest.GetAttr("clip", clip), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(clip, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "bidirectional");
    EXPECT_EQ(op_dest.GetAttr("input_forget", input_forget), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_forget, 1);
}

// 场景1：列表属性正常解析（FLOATS → vector<float>，STRINGS → vector<string>，含负值）
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, ParseListAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"activation_alpha","type":6,"floats":[0.1,-0.2]},)"
        R"({"name":"activation_beta","type":6,"floats":[0.3]},)"
        R"({"name":"activations","type":8,"strings":["sigmoid","tanh","tanh"]}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    std::vector<float> alpha;
    std::vector<float> beta;
    std::vector<std::string> activations;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("activation_alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_EQ(alpha.size(), static_cast<size_t>(2));
    EXPECT_FLOAT_EQ(alpha[0], 0.1f);
    EXPECT_FLOAT_EQ(alpha[1], -0.2f);
    EXPECT_EQ(op_dest.GetAttr("activation_beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_EQ(beta.size(), static_cast<size_t>(1));
    EXPECT_FLOAT_EQ(beta[0], 0.3f);
    EXPECT_EQ(op_dest.GetAttr("activations", activations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(activations.size(), static_cast<size_t>(3));
    EXPECT_EQ(activations[0], "sigmoid");
    EXPECT_EQ(activations[1], "tanh");
    EXPECT_EQ(activations[2], "tanh");
}

// 场景1：量化属性解析（4 个 float 标量 + quant_dtype int64 + sqrt 标志 x=true/h=false）
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, ParseQuantAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"quant_scale_x","type":1,"f":"0.25"},)"
                                               R"({"name":"quant_offset_x","type":1,"f":"-0.5"},)"
                                               R"({"name":"quant_scale_h","type":1,"f":"0.125"},)"
                                               R"({"name":"quant_offset_h","type":1,"f":"1.5"},)"
                                               R"({"name":"quant_dtype","type":2,"i":2},)"
                                               R"({"name":"quant_sqrt_mode_x","type":2,"i":1},)"
                                               R"({"name":"quant_sqrt_mode_h","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    float scale_x = 0.0f;
    float offset_x = 0.0f;
    float scale_h = 0.0f;
    float offset_h = 0.0f;
    int64_t quant_dtype = 0;
    bool sqrt_x = false;
    bool sqrt_h = true;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("quant_scale_x", scale_x), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale_x, 0.25f);
    EXPECT_EQ(op_dest.GetAttr("quant_offset_x", offset_x), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset_x, -0.5f);
    EXPECT_EQ(op_dest.GetAttr("quant_scale_h", scale_h), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale_h, 0.125f);
    EXPECT_EQ(op_dest.GetAttr("quant_offset_h", offset_h), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset_h, 1.5f);
    EXPECT_EQ(op_dest.GetAttr("quant_dtype", quant_dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(quant_dtype, 2);
    EXPECT_EQ(op_dest.GetAttr("quant_sqrt_mode_x", sqrt_x), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_x);
    EXPECT_EQ(op_dest.GetAttr("quant_sqrt_mode_h", sqrt_h), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_h);
}

// 场景2：无 attribute 键 / attribute 为空数组——迁移前等价于无属性节点，任何属性都不写出（含 sqrt 标志）
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, UseDefaultsWhenNoAttributeKeyOrEmptyArray)
{
    ge::Operator op_src = CreateOperator("lstm_cache_src");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    int64_t hidden_size = 0;
    bool sqrt_x = true;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("quant_sqrt_mode_x", sqrt_x), ge::GRAPH_SUCCESS);

    ge::Operator op_src2 = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest2 = CreateOperator("basic_lstm");
    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src2, op_dest2), domi::SUCCESS);
    EXPECT_NE(op_dest2.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest2.GetAttr("quant_sqrt_mode_h", sqrt_x), ge::GRAPH_SUCCESS);
}

// 场景4：属性列表非空时 sqrt 标志一定被写出；i=0 时仍为 false（迁移前循环内无条件 SetAttr）
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, QuantSqrtModeFlagsWrittenFalseWhenZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"quant_dtype","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    bool sqrt_x = true;
    bool sqrt_h = true;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("quant_sqrt_mode_x", sqrt_x), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_x);
    EXPECT_EQ(op_dest.GetAttr("quant_sqrt_mode_h", sqrt_h), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_h);
}

// 场景4：quant_sqrt_mode_h 无 type 校验（误标为 STRING 仍按 i 读取），且置 true 后不回置 false
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, QuantSqrtModeNoTypeCheckAndNeverResets)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"quant_sqrt_mode_h","type":3,"i":1,"s":"1"},)"
                                               R"({"name":"quant_sqrt_mode_h","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    bool sqrt_h = false;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("quant_sqrt_mode_h", sqrt_h), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_h);
}

// 场景4：FLOAT 属性在但 f 键缺省（proto3 省略 0）→ 0.0，不落回默认值；f 非法 → FAILED
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, FloatAttrWithoutFKeyReadsZeroAndInvalidFFails)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"clip","type":1},)"
                                               R"({"name":"quant_offset_h","type":1}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    float clip = 1.0f;
    float offset_h = 1.0f;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("clip", clip), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(clip, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("quant_offset_h", offset_h), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset_h, 0.0f);

    ge::Operator op_src2 = CreateSourceOperator(R"({"attribute":[{"name":"clip","type":1,"f":"abc"}]})");
    ge::Operator op_dest2 = CreateOperator("basic_lstm");
    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src2, op_dest2), domi::FAILED);
}

// 场景4：type 与声明不符按缺失处理（hidden_size 误标 FLOAT、direction 误标 INT、
// activation_alpha 误标 INTS、input_forget 误标 STRING）——均不写出属性
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":1,"f":"4"},)"
                                               R"({"name":"direction","type":2,"i":1},)"
                                               R"({"name":"activation_alpha","type":7,"ints":[1,2]},)"
                                               R"({"name":"input_forget","type":3,"s":"1"}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    int64_t hidden_size = 0;
    std::string direction;
    std::vector<float> alpha;
    int64_t input_forget = 0;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("activation_alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("input_forget", input_forget), ge::GRAPH_SUCCESS);
}

// 场景4：空列表——属性在且 type 正确但 floats/strings 键缺省（proto3 空 repeated 省略）→ 写出空 vector
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, EmptyFloatsAndStringsWriteEmptyVectors)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"activation_beta","type":6},)"
                                               R"({"name":"activations","type":8}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    std::vector<float> beta;
    std::vector<std::string> activations;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("activation_beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(beta.empty());
    EXPECT_EQ(op_dest.GetAttr("activations", activations), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(activations.empty());
}

// 场景4：同名重复属性——标量后者生效（hidden_size 8），列表属性按序累加（alpha=[1.0,2.0,3.0]）
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, DuplicatedScalarsLastWinsListsAccumulate)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2,"i":4},)"
                                               R"({"name":"activation_alpha","type":6,"floats":[1.0]},)"
                                               R"({"name":"hidden_size","type":2,"i":8},)"
                                               R"({"name":"activation_alpha","type":6,"floats":[2.0,3.0]}]})");
    ge::Operator op_dest = CreateOperator("basic_lstm");
    int64_t hidden_size = 0;
    std::vector<float> alpha;

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 8);
    EXPECT_EQ(op_dest.GetAttr("activation_alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_EQ(alpha.size(), static_cast<size_t>(3));
    EXPECT_FLOAT_EQ(alpha[0], 1.0f);
    EXPECT_FLOAT_EQ(alpha[1], 2.0f);
    EXPECT_FLOAT_EQ(alpha[2], 3.0f);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxBasicLSTMInplaceFillWindowCachePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("basic_lstm");

    EXPECT_EQ(domi::ParseParamBasicLSTMInplaceFillWindowCache(op_src, op_dest), domi::FAILED);
}

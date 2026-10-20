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
 * 用例说明：BatchNormalization onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：norm/batch_norm/framework/batch_normalization_onnx_plugin.cpp（注册自定义算子名
 * BatchNorm，OriginOpType 覆盖 ai.onnx::8~18::BatchNormalization；迁移前函数名
 * domi::ParseParamsBatchNorm，迁移后保持同名）。
 * 建议放置：norm/batch_norm/tests/ut/framework/test_batch_normalization_onnx_plugin.cpp，
 * include 路径为 "../../../framework/batch_normalization_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 逐条对照迁移前源码 ParseParamsBatchNorm：
 *   - epsilon（FLOAT，type=1）：初值（即默认值）0.00001；命中"首个" name==epsilon 且 type==FLOAT
 *     的属性后 break（同名重复时先出现者生效）；type 不符按缺失处理（继续向后扫，全部不符 → 默认值）；
 *     f 以 JSON 字符串承载，StrToFloat 解析失败 → FAILED；属性 type=FLOAT 但 f 键缺省
 *     （GE 序列化省略值为 0 的标量）→ epsilon=0.0，**不得**落回默认值 0.00001；
 *   - training_mode（INT，type=2）：初值 0；同样是"命中即 break"的独立循环；i 键缺省按 0；
 *     非 0/1 的值不报错（只有恰好等于 1 才算训练模式）；
 *   - is_training（bool）= (training_mode == 1)；
 *   - 恒定写出：data_format="NCHW"、onnx="onnx"；本插件不写 name 属性；
 *   - 属性缺失 / 无 attribute 键：SUCCESS + 默认值；
 *   - 非法 attribute JSON（语法错误，或 f 字段类型非法触发 nlohmann 异常）→ FAILED。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr / dynamic_cast NodeProto 失败 → FAILED 的分支随 protobuf 解耦消失
 *     （迁移后入参即 ge::Operator）；
 *   - 本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc），故输入侧无面外语义。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../framework/batch_normalization_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectFloatAttr(const ge::Operator& op_dest, const char* name, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}

void ExpectBoolAttr(const ge::Operator& op_dest, const char* name, bool expect)
{
    bool value = !expect;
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

// 场景1：正常解析——epsilon（f 字符串形态）与 training_mode 同时生效，恒定属性写出
TEST(OnnxBatchNormalizationPluginTest, ParseEpsilonAndTrainingMode)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.25"},)"
                                               R"({"name":"training_mode","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("batchnorm");

    EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 0.25f);
    ExpectBoolAttr(op_dest, "is_training", true);
    ExpectStringAttr(op_dest, "data_format", "NCHW");
    ExpectStringAttr(op_dest, "onnx", "onnx");
}

// 场景2：属性缺失（空属性数组 / 无 attribute 键）——epsilon 取默认 0.00001，is_training=false
TEST(OnnxBatchNormalizationPluginTest, UseDefaultsWhenAttributesMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
        ExpectBoolAttr(op_dest, "is_training", false);
        ExpectStringAttr(op_dest, "data_format", "NCHW");
        ExpectStringAttr(op_dest, "onnx", "onnx");
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
        ExpectBoolAttr(op_dest, "is_training", false);
    }
}

// 场景4（三件套之二）：属性存在但缺 f 键 → epsilon=0.0，不得落回默认值 0.00001；
// f 显式写字符串 "0" 同样是 0.0
TEST(OnnxBatchNormalizationPluginTest, ParseZeroEpsilonWhenFFieldOmitted)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "epsilon", 0.0f);
        ExpectBoolAttr(op_dest, "is_training", false);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0"}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "epsilon", 0.0f);
    }
}

// 场景3（三件套之三）：f 字段非法（非数值字符串 / 类型不是字符串）→ FAILED
TEST(OnnxBatchNormalizationPluginTest, ReturnFailedWhenEpsilonFFieldInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"not-float"}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::FAILED);
    }
    {
        // f 为 JSON 数值而非字符串（冒烟：与"f 是字符串"的承载约定不符）→ nlohmann 类型异常 → FAILED
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":0.25}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::FAILED);
    }
}

// 场景4：同名 epsilon 重复且均合法——迁移前"命中即 break"，先出现者生效（2.0，不是 3.0）
TEST(OnnxBatchNormalizationPluginTest, FirstValidEpsilonWinsWithBreak)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"2.0"},)"
                                               R"({"name":"epsilon","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("batchnorm");

    EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 2.0f);
}

// 场景4：type 与声明不符按缺失处理——首个 epsilon 误标 INT 被跳过，继续扫到合法的 0.5；
// 全部不符则保留默认值 0.00001
TEST(OnnxBatchNormalizationPluginTest, SkipEpsilonWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":2,"i":5},)"
                                                   R"({"name":"epsilon","type":1,"f":"0.5"}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "epsilon", 0.5f);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":7,"ints":[1]}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
    }
}

// 场景1/4：training_mode 仅恰好等于 1 才置 is_training=true；i 键缺省（proto3 零值省略）/ 0 / 2
// 均为 false
TEST(OnnxBatchNormalizationPluginTest, ParseTrainingModeIsTrainingOnlyWhenOne)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"training_mode","type":2,"i":1}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "is_training", true);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"training_mode","type":2,"i":2}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "is_training", false);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"training_mode","type":2}]})");
        ge::Operator op_dest = CreateOperator("batchnorm");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "is_training", false);
    }
}

// 场景4：training_mode 的 type 与声明不符按缺失处理（type=7 的 ints 列表不参与解析），
// 继续向后扫到合法的 type=2、i=1 → true
TEST(OnnxBatchNormalizationPluginTest, SkipTrainingModeWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"training_mode","type":7,"ints":[1]},)"
                                               R"({"name":"training_mode","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("batchnorm");

    EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "is_training", true);
}

// 场景3：非法 attribute JSON——截断 / 非法字面量 → FAILED
TEST(OnnxBatchNormalizationPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("batchnorm");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.5")");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator("not json at all");
        EXPECT_EQ(domi::ParseParamsBatchNorm(op_src, op_dest), domi::FAILED);
    }
}

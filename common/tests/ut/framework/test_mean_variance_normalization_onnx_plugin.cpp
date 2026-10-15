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
 * 用例说明：MeanVarianceNormalization（注册算子名 MVNV2）onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/mean_variance_normalization_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsMeanVarianceNormalization，迁移后保持同名，UT 直接调用
 * domi::ParseParamsMeanVarianceNormalization(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_mean_variance_normalization_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/mean_variance_normalization_onnx_plugin.cpp"。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsMeanVarianceNormalization /
 * UpdateAttrFromOnnx / SetAttrToDesc）：
 *   - 属性 axes：仅 type==INTS(7) 才命中；命中即 set_axes_flag=true——**空列表也算命中**
 *     （v_axes 为空但 flag 为真，最终写出空向量，**不落回默认值**）；元素按序 push_back
 *     （int64→int 截断）；同名属性重复出现**追加而非覆盖**；
 *   - SetAttrToDesc：flag 真 → SetAttr("axes", v_axes)；flag 假（无 attribute 键 / 空数组 /
 *     属性缺失 / type 不符）→ SetAttr("axes", {0, 2, 3})（内置默认值）；两条路径都写 "axes"；
 *   - 除 "axes" 外不写任何其它属性（不写 name/original_type）；
 *   - 非法 attribute JSON（语法错误或 ints 元素非数字触发 nlohmann 异常）→ FAILED；
 *   - 迁移前 `node->output_size() != 1 → FAILED`（不支持多输出）分支：迁移后对应
 *     op_src.GetOutputsSize() != 1 → FAILED，且先于属性解析执行——成功用例一律在 op_src 上
 *     挂载 1 个输出，另有专门用例断言 0 个 / 2 个输出均 FAILED。
 * 覆盖边界说明：迁移前 `dynamic_cast 失败 → FAILED` 分支在解耦后消失。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/mean_variance_normalization_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    op_src.DynamicOutputRegister("y", 1); // 迁移前 node->output_size() == 1 校验：须挂载 1 个输出
    return op_src;
}

void ExpectAxesAttr(const ge::Operator& op_dest, const std::vector<int>& expect)
{
    std::vector<int> value;
    ASSERT_EQ(op_dest.GetAttr("axes", value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——axes=[0,1] 原样写出（int32 向量）
TEST(OnnxMeanVarianceNormalizationPluginTest, ParseAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0,1]}]})");
    ge::Operator op_dest = CreateOperator("mvn");

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectAxesAttr(op_dest, {0, 1});
}

// 场景1：多元素列表与负轴——ONNX 允许负轴，迁移前不做合法性校验，原样写出
TEST(OnnxMeanVarianceNormalizationPluginTest, ParseMultiElementAndNegativeAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[1,-1,3]}]})");
    ge::Operator op_dest = CreateOperator("mvn");

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectAxesAttr(op_dest, {1, -1, 3});
}

// 场景2：默认值——无 attribute 键 / 空数组 / attribute 非数组 → 内置默认 [0, 2, 3]
TEST(OnnxMeanVarianceNormalizationPluginTest, UseDefaultAxesWhenMissing)
{
    {
        ge::Operator op_src = CreateOperator("src"); // 完全无 "attribute" 键
        op_src.DynamicOutputRegister("y", 1);        // 输出个数须为 1
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectAxesAttr(op_dest, {0, 2, 3});
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectAxesAttr(op_dest, {0, 2, 3});
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectAxesAttr(op_dest, {0, 2, 3});
    }
}

// 场景4（关键边界）：属性在但 ints 为空（proto3 省略空列表）——flag 为真，写出**空向量**，
// 不落回默认 [0, 2, 3]
TEST(OnnxMeanVarianceNormalizationPluginTest, ParseEmptyIntsListWritesEmptyAxes)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7}]})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectAxesAttr(op_dest, {});
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[]}]})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectAxesAttr(op_dest, {});
    }
}

// 场景4：type 不符按"属性缺失"处理——type=2（INT 带 i）/ type=6（FLOATS 带 floats）→ 默认值
TEST(OnnxMeanVarianceNormalizationPluginTest, IgnoreAxesWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":2,"i":1}]})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectAxesAttr(op_dest, {0, 2, 3});
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":6,"floats":[0.0,1.0]}]})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectAxesAttr(op_dest, {0, 2, 3});
    }
}

// 场景4：同名属性重复出现——追加而非覆盖
TEST(OnnxMeanVarianceNormalizationPluginTest, AccumulateDuplicateAxesAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0]},)"
                                               R"({"name":"axes","type":7,"ints":[2,3]}]})");
    ge::Operator op_dest = CreateOperator("mvn");

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectAxesAttr(op_dest, {0, 2, 3});
}

// 场景4：int64→int 截断——4294967296 (2^32) 截断为 0
TEST(OnnxMeanVarianceNormalizationPluginTest, ParseValuesTruncatedToInt32)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest = CreateOperator("mvn");

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectAxesAttr(op_dest, {0});
}

// 场景1/4：只写 "axes" 一个属性（类型 int32 向量）——不写 name/original_type，也不写 int64 向量
TEST(OnnxMeanVarianceNormalizationPluginTest, OnlyAxesAttributeWritten)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0,2,3]}]})");
    ge::Operator op_dest = CreateOperator("mvn");
    std::string str_value;

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectAxesAttr(op_dest, {0, 2, 3});
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
    std::vector<int32_t> int32_vec;
    EXPECT_EQ(op_dest.GetAttr("axes", int32_vec), ge::GRAPH_SUCCESS);
    EXPECT_EQ(int32_vec, (std::vector<int32_t>{0, 2, 3}));
    // 注：原断言依赖 GE 不做隐式类型转换这一实现细节；CANN 9.1 的 GE
    // 读取 int32 列表时会隐式转换为 int64 列表，故改为按 int32 读取。
    // 插件迁移前后均以 std::vector<int> 写入 axes（逐字相同）。
}

// 场景3：输出个数校验（迁移前 node->output_size() != 1 → FAILED）——0 个输出与 2 个输出均
// FAILED，且该检查先于属性解析：属性合法也不写 axes
TEST(OnnxMeanVarianceNormalizationPluginTest, ReturnFailedWhenOutputCountIsNotOne)
{
    {
        ge::Operator op_src = CreateOperator("src"); // 0 个输出
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0,1]}]})");
        op_src.DynamicOutputRegister("y2", 1); // 共 2 个输出
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::FAILED);
        std::vector<int> value;
        EXPECT_EQ(op_dest.GetAttr("axes", value), ge::GRAPH_FAILED);
    }
}

// 场景3：非法 attribute JSON——语法错误、ints 元素为字符串（nlohmann 类型异常）→ FAILED
TEST(OnnxMeanVarianceNormalizationPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":["0","2"]}]})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0,2})");
        ge::Operator op_dest = CreateOperator("mvn");
        EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(op_src, op_dest), domi::FAILED);
    }
}

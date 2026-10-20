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
 * 用例说明：NPUBoundingBoxEncode onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsBoundingBoxEncode(const ge::Operator&, ge::Operator&)
 * 并保持迁移前语义（REGISTER_CUSTOM_OP("BoundingBoxEncode")，注册
 * npu::1::NPUBoundingBoxEncode 与 ai.onnx::11..18::NPUBoundingBoxEncode）：
 *   - 八个 FLOAT 属性 means0..means3 / stds0..stds3（仅 type=FLOAT=1 生效，迁移前为
 *     "attr_map 命中 && type == FLOAT" 双重校验）→ op_dest 属性 means / stds（vector<float>，恒写出）；
 *   - means 初值全 0.0f、stds 初值全 1.0f；属性缺失 / type 不符（如误标 INT/FLOATS）→ 保持初值；
 *   - "f" 以 JSON 字符串承载：解析失败（非数字/空串）→ FAILED；
 *   - 属性在但 "f" 键缺省（GE 省略值为 0 的 f 字段）：按 0.0f 取值，**不回落**初值
 *     （stds 因此会从 1.0f 变为 0.0f）；
 *   - 未在 attr_map 中的属性名（如 means4、bias）被忽略；
 *   - 同名属性重复出现：后者生效；
 *   - 负值 / 大值原样透传（迁移前不做范围校验）；
 *   - 非法 attribute JSON：返回 FAILED。
 * 覆盖边界说明：迁移前 op_src reinterpret_cast NodeProto 失败分支在解耦后不可达；
 * 本插件无动态输入/输出注册、无 name/original_type 属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_bounding_box_encode_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../src/framework/bounding_box_encode_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——means0..3 / stds0..3 逐个取值后按固定顺序写成 4 元 vector<float>
TEST(OnnxNpuBoundingBoxEncodePluginTest, ParseMeansAndStds)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"means0","type":1,"f":"-1.5"},)"
                                               R"({"name":"means1","type":1,"f":"2.5"},)"
                                               R"({"name":"means2","type":1,"f":"0"},)"
                                               R"({"name":"means3","type":1,"f":"4"},)"
                                               R"({"name":"stds0","type":1,"f":"0.5"},)"
                                               R"({"name":"stds1","type":1,"f":"1.5"},)"
                                               R"({"name":"stds2","type":1,"f":"2"},)"
                                               R"({"name":"stds3","type":1,"f":"3"}]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    ASSERT_EQ(means.size(), 4u);
    EXPECT_FLOAT_EQ(means[0], -1.5f);
    EXPECT_FLOAT_EQ(means[1], 2.5f);
    EXPECT_FLOAT_EQ(means[2], 0.0f);
    EXPECT_FLOAT_EQ(means[3], 4.0f);
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    ASSERT_EQ(stds.size(), 4u);
    EXPECT_FLOAT_EQ(stds[0], 0.5f);
    EXPECT_FLOAT_EQ(stds[1], 1.5f);
    EXPECT_FLOAT_EQ(stds[2], 2.0f);
    EXPECT_FLOAT_EQ(stds[3], 3.0f);
}

// 场景2：attribute 数组为空——means 全 0.0f、stds 全 1.0f，SUCCESS
TEST(OnnxNpuBoundingBoxEncodePluginTest, UseDefaultsWhenAttributeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    EXPECT_EQ(means, (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stds, (std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f}));
}

// 场景2：op_src 无 attribute 键——同样落初值，SUCCESS
TEST(OnnxNpuBoundingBoxEncodePluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    EXPECT_EQ(means, (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stds, (std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f}));
}

// 场景4：proto3 零值缺键——属性在但 "f" 键缺省按 0.0f 取值：stds0 由初值 1.0f 变 0.0f
TEST(OnnxNpuBoundingBoxEncodePluginTest, AttributeWithoutFKeyIsZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"stds0","type":1},{"name":"means2","type":1}]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    EXPECT_EQ(means, (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stds, (std::vector<float>{0.0f, 1.0f, 1.0f, 1.0f}));
}

// 场景4：type 不符——means0 误标 INT、stds0 误标 FLOATS：迁移前均按缺失处理（保持初值）
TEST(OnnxNpuBoundingBoxEncodePluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"means0","type":2,"i":5},)"
                                               R"({"name":"stds0","type":6,"floats":[9,9]},)"
                                               R"({"name":"stds3","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    EXPECT_EQ(means, (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stds, (std::vector<float>{1.0f, 1.0f, 1.0f, 2.0f}));
}

// 场景4：attr_map 之外的属性名（means4 / bias）被忽略，不影响解析结果
TEST(OnnxNpuBoundingBoxEncodePluginTest, UnknownAttrNameIsIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"means4","type":1,"f":"9"},)"
                                               R"({"name":"bias","type":1,"f":"8"},)"
                                               R"({"name":"means1","type":1,"f":"1.25"}]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    EXPECT_EQ(means, (std::vector<float>{0.0f, 1.25f, 0.0f, 0.0f}));
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stds, (std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f}));
}

// 场景1：负值 / 科学计数法 / 大值原样透传（迁移前不做范围校验）
TEST(OnnxNpuBoundingBoxEncodePluginTest, ParseNegativeAndLargeValues)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"means1","type":1,"f":"-2.25"},)"
                                               R"({"name":"stds0","type":1,"f":"1e-3"},)"
                                               R"({"name":"stds3","type":1,"f":"100"}]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    EXPECT_EQ(means, (std::vector<float>{0.0f, -2.25f, 0.0f, 0.0f}));
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stds, (std::vector<float>{1e-3f, 1.0f, 1.0f, 100.0f}));
}

// 场景4：同名属性重复出现——后者生效
TEST(OnnxNpuBoundingBoxEncodePluginTest, DuplicateAttrLastOneWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"means0","type":1,"f":"1"},)"
                                               R"({"name":"means0","type":1,"f":"2"},)"
                                               R"({"name":"stds2","type":1,"f":"0.5"},)"
                                               R"({"name":"stds2","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");
    std::vector<float> means;
    std::vector<float> stds;

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("means", means), ge::GRAPH_SUCCESS);
    EXPECT_EQ(means, (std::vector<float>{2.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(op_dest.GetAttr("stds", stds), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stds, (std::vector<float>{1.0f, 1.0f, 0.25f, 1.0f}));
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxNpuBoundingBoxEncodePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::FAILED);
}

// 场景3：f 为非数字字符串——StrToFloat 解析失败返回 FAILED（解耦后新增失败分支）
TEST(OnnxNpuBoundingBoxEncodePluginTest, ReturnFailedWhenFloatStringInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"stds1","type":1,"f":"abc"}]})");
    ge::Operator op_dest = CreateOperator("bounding_box_encode");

    EXPECT_EQ(domi::ParseParamsBoundingBoxEncode(op_src, op_dest), domi::FAILED);
}

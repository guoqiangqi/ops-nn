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
 * 用例说明：Int8Conv onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsInt8Conv(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 属性（按出现顺序，后者覆盖标量、列表追加）：
 *       strides/pads/dilations：仅 INTS(7) → vector<int32>；
 *       groups：仅 INT(2) → 写出 int32，默认 1；
 *       Y_scale：仅 FLOAT(1)，f 以 JSON 字符串承载，缺 f 键取 0.0（不落回默认值），f 非法 → FAILED；
 *       Y_zero_point：仅 INT(2) → 写出 int64，缺 i 键取 0，默认 0；
 *       名字含 "scale" 的其他属性（含类型不符的 Y_scale）：无类型校验，f 值按出现顺序入列；
 *       order：仅 STRING(3)，默认 "NCHW"，缺 s 键取 ""；
 *   - order 归一：NCHW → strides/dilations 头部各插 2 个 1；NHWC → 头尾各插 1 个 1；
 *     其他值只告警不失败、不插入；
 *   - 写出属性：name（迁移前 node->name()，解耦后取 op_src 名称）、strides/pads/dilations
 *     （vector<int32>）、groups（int32）、Y_scale（float）、Y_zero_point（int64）、
 *     scale（float，= 第 3 个含 "scale" 的属性值）、order（string）、
 *     original_type = "ai.onnx::11::Int8Conv"（先于属性解析写出，失败时也已生效）；
 *   - 非法 attribute JSON → FAILED。
 * 覆盖边界说明（本 UT 不覆盖，属迁移前既有行为）：含 "scale" 的属性不足 3 个时，迁移前后
 * `scale[SCALE_INDEX=2]` 都是 vector 越界访问（UB），因此本文件所有用例均给出 ≥3 个含
 * "scale" 的属性（含"全部可选属性缺失"场景）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_int8_conv_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/int8_conv_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 读取 int32 列表属性并整体比较（先断言属性存在，再逐元素比较）
void ExpectIntList(ge::Operator& op, const std::string& key, const std::vector<int32_t>& expect)
{
    std::vector<int32_t> actual;
    ASSERT_EQ(op.GetAttr(key, actual), ge::GRAPH_SUCCESS);
    ASSERT_EQ(actual.size(), expect.size());
    for (size_t i = 0; i < expect.size(); ++i) {
        EXPECT_EQ(actual[i], expect[i]);
    }
}
} // namespace

// 场景1：正常解析——全属性 NCHW，strides/dilations 头部插入 2 个 1；scale 取第 3 个含
// "scale" 的属性（SCALE_INDEX=2）
TEST(OnnxInt8ConvPluginTest, ParseAllAttributesNCHW)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"conv_scale","type":1,"f":"0.25"},{"name":"Y_scale","type":1,"f":"0.5"},)"
        R"({"name":"Y_zero_point","type":2,"i":3},{"name":"strides","type":7,"ints":[2,2]},)"
        R"({"name":"pads","type":7,"ints":[1,1,1,1]},{"name":"dilations","type":7,"ints":[2,2]},)"
        R"({"name":"groups","type":2,"i":2},{"name":"order","type":3,"s":"NCHW"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    std::string order;
    std::string original_type;
    std::string name;
    int32_t groups = 0;
    int64_t y_zero_point = 0;
    float y_scale = 0.0f;
    float scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    ExpectIntList(op_dest, "strides", {1, 1, 2, 2});
    ExpectIntList(op_dest, "dilations", {1, 1, 2, 2});
    ExpectIntList(op_dest, "pads", {1, 1, 1, 1});
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 2);
    EXPECT_EQ(op_dest.GetAttr("Y_scale", y_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(y_scale, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("Y_zero_point", y_zero_point), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y_zero_point, 3);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.25f); // 第 3 个含 "scale" 的属性 conv_scale
    EXPECT_EQ(op_dest.GetAttr("order", order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(order, "NCHW");
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8Conv");
}

// 场景1：正常解析——NHWC 时 strides/dilations 头尾各插 1 个 1，pads 不变
TEST(OnnxInt8ConvPluginTest, ParseNHWCOrderInsertsAtBothEnds)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"y_scale","type":1,"f":"0.125"},{"name":"strides","type":7,"ints":[3,3]},)"
        R"({"name":"dilations","type":7,"ints":[2,2]},{"name":"pads","type":7,"ints":[1,1,1,1]},)"
        R"({"name":"order","type":3,"s":"NHWC"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    std::string order;
    float scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    ExpectIntList(op_dest, "strides", {1, 3, 3, 1});
    ExpectIntList(op_dest, "dilations", {1, 2, 2, 1});
    ExpectIntList(op_dest, "pads", {1, 1, 1, 1});
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.125f);
    EXPECT_EQ(op_dest.GetAttr("order", order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(order, "NHWC");
}

// 场景4：order 非 NCHW/NHWC（仅告警）——strides/dilations 不做任何插入，仍返回 SUCCESS
TEST(OnnxInt8ConvPluginTest, UnknownOrderKeepsListsUnchanged)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"y_scale","type":1,"f":"0.125"},{"name":"strides","type":7,"ints":[2,2]},)"
        R"({"name":"dilations","type":7,"ints":[4,4]},{"name":"order","type":3,"s":"NCHWX"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    std::string order;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    ExpectIntList(op_dest, "strides", {2, 2});
    ExpectIntList(op_dest, "dilations", {4, 4});
    EXPECT_EQ(op_dest.GetAttr("order", order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(order, "NCHWX");
}

// 场景2：默认值——除 3 个含 "scale" 的属性外全部缺失：order 默认 NCHW（strides/dilations
// 由空列表插入 2 个 1 得到 {1,1}），pads 为空列表，groups=1，Y_scale=0.0，Y_zero_point=0
TEST(OnnxInt8ConvPluginTest, UseDefaultsWhenOptionalAttributesMissing)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"conv_scale","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    std::string order;
    int32_t groups = 9;
    int64_t y_zero_point = 9;
    float y_scale = 9.0f;
    float scale = 0.0f;
    std::vector<int32_t> pads;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    ExpectIntList(op_dest, "strides", {1, 1});
    ExpectIntList(op_dest, "dilations", {1, 1});
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(pads.empty());
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 1);
    EXPECT_EQ(op_dest.GetAttr("Y_scale", y_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(y_scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("Y_zero_point", y_zero_point), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y_zero_point, 0);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.25f);
    EXPECT_EQ(op_dest.GetAttr("order", order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(order, "NCHW");
}

// 场景4：proto3 省略零值——groups/Y_zero_point 属性存在但缺 "i" 键 → 0；
// Y_scale 属性存在但缺 "f" 键 → 0.0（不落回默认值）
TEST(OnnxInt8ConvPluginTest, ParseZeroWhenIFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"conv_scale","type":1,"f":"0.25"},{"name":"Y_scale","type":1},)"
        R"({"name":"Y_zero_point","type":2},{"name":"groups","type":2},)"
        R"({"name":"strides","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    int32_t groups = 9;
    int64_t y_zero_point = 9;
    float y_scale = 9.0f;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 0);
    EXPECT_EQ(op_dest.GetAttr("Y_zero_point", y_zero_point), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y_zero_point, 0);
    EXPECT_EQ(op_dest.GetAttr("Y_scale", y_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(y_scale, 0.0f);
    ExpectIntList(op_dest, "strides", {1, 1, 2, 2});
}

// 场景4：type 不符按缺失处理——strides 标成 FLOATS、groups 标成 FLOAT、order 标成 INT
// 均被忽略：strides 空列表按 NCHW 补 {1,1}，groups 默认 1，order 默认 "NCHW"
TEST(OnnxInt8ConvPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"conv_scale","type":1,"f":"0.25"},{"name":"strides","type":6,"floats":[2.0,2.0]},)"
        R"({"name":"groups","type":1,"f":"2.0"},{"name":"order","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    std::string order;
    int32_t groups = 9;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    ExpectIntList(op_dest, "strides", {1, 1});
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 1);
    EXPECT_EQ(op_dest.GetAttr("order", order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(order, "NCHW");
}

// 场景4：名字命中 "Y_scale" 但 type 不符（INT）——迁移前不进入 Y_scale 分支，
// 落入含 "scale" 的无类型校验分支（attr.f() 取 0.0），第 3 个含 "scale" 属性变为 0.0
TEST(OnnxInt8ConvPluginTest, YScaleWithMismatchedTypeFallsIntoScaleList)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"Y_scale","type":2,"i":7},{"name":"conv_scale","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    float y_scale = 9.0f;
    float scale = 9.0f;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("Y_scale", y_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(y_scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f); // 含 scale 列表 = [0.5, 0.5, 0.0(Y_scale), 0.25]，索引 2 为 0.0
}

// 场景4：负值与同名属性重复——标量 groups 后者覆盖（-3）；列表 pads 追加不覆盖
// （{1,2} + {-3,-4}）；含 "scale" 的属性允许负值原样透传
TEST(OnnxInt8ConvPluginTest, ParseNegativeValuesAndDuplicateListAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"conv_scale","type":1,"f":"-0.25"},{"name":"groups","type":2,"i":-1},)"
        R"({"name":"groups","type":2,"i":-3},{"name":"pads","type":7,"ints":[1,2]},)"
        R"({"name":"pads","type":7,"ints":[-3,-4]}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    int32_t groups = 0;
    float scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, -3);
    ExpectIntList(op_dest, "pads", {1, 2, -3, -4});
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, -0.25f);
    ExpectIntList(op_dest, "strides", {1, 1}); // order 缺失按默认 NCHW
}

// 场景3：非法 attribute JSON → FAILED；original_type 已先于属性解析写出（与迁移前顺序一致）
TEST(OnnxInt8ConvPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("int8_conv");
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8Conv");
}

// 场景4：order 属性在但缺 "s" 键（proto3 省略空串）→ order 写出 ""，不触发任何插入
TEST(OnnxInt8ConvPluginTest, ParseEmptyOrderWhenSKeyOmitted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"x_scale","type":1,"f":"0.5"},{"name":"w_scale","type":1,"f":"0.5"},)"
        R"({"name":"conv_scale","type":1,"f":"0.25"},{"name":"strides","type":7,"ints":[2,2]},)"
        R"({"name":"order","type":3}]})");
    ge::Operator op_dest = CreateOperator("int8_conv");
    std::string order = "dummy";

    EXPECT_EQ(domi::ParseParamsInt8Conv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("order", order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(order, "");
    ExpectIntList(op_dest, "strides", {2, 2}); // 非 NCHW/NHWC，不插入 1
}

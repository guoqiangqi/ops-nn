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
 * 用例说明：AscendQuant onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持迁移前函数名与签名
 * domi::ParseParamsAscendQuant(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - scale / offset（仅 type=FLOAT=1）：attr.f() 写出同名 float 属性（offset 不取反）；
 *     默认 0.0；
 *   - round_mode（仅 type=STRING=3）：attr.s() 写出 round_mode(std::string)；默认 "Round"；
 *     属性在但 s 键缺省（proto3 省略空串）→ 写出 ""，覆盖默认值；
 *     框架的属性 JSON 对 "s" 做了 protobuf CEscape 转义，须按 UnescapeOnnxString 还原
 *     （见 UnescapeRoundModeFromFrameworkEscapedString）；
 *   - sqrt_mode：迁移前**没有 type 校验**，属性名命中且 i != 0 → 写出 sqrt_mode(bool)=true；
 *   - dst_type：迁移前**没有 type 校验**，取 attr.s() 后只裁剪尾部空格
 *     （迁移前：int pos = find_last_not_of(' '); if (pos != 0) erase(pos + 1);），
 *     裁剪后 "INT16" → dtype=DT_INT16(6)、"INT4" → dtype=DT_INT4(29)，其余保持默认 DT_INT8(2)；
 *     首部空格不裁剪、空串 / 全空格 → 空串 → 默认；
 *   - 迁移前是单层 if/else if 链且无 break：同名属性重复时最后一个生效；
 *   - 属性缺失 / 无 attribute 键 / type 不符：使用默认值（dst_type=2、scale=0.0、offset=0.0、
 *     sqrt_mode=false、round_mode="Round"），返回 SUCCESS；
 *   - f 以 JSON 字符串承载（"f":"0.25"）：StrToFloat 解析失败（非数字 / 空串 / 带尾随字符）→ FAILED；
 *     属性在但 f 键缺省 → 按 0.0 取值，不落回默认值；
 *   - 非法 attribute JSON → FAILED。
 * 输入覆盖说明：迁移前实现随后会按 op_dest 的输入/输出个数把 TensorDesc 格式改为 NCHW
 * （UpdateInputDesc/UpdateOutputDesc 失败 → FAILED），这部分与 protobuf 无关、迁移前后逐字不变；
 * 属性用例使用无输入/输出的 Operator；描述符回归验证同名属性不影响格式更新。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * quant/ascend_quant/tests/ut/framework/test_ascend_quant_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../framework/ascend_quant_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——五个属性均取非默认值，逐属性校验键名与类型
TEST(OnnxAscendQuantPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1,"f":"0.5"},{"name":"offset","type":1,"f":"1.5"},)"
        R"({"name":"sqrt_mode","type":2,"i":1},{"name":"round_mode","type":3,"s":"Trunc"},)"
        R"({"name":"dst_type","type":3,"s":"INT16"}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    float scale = -1.0f;
    float offset = -1.0f;
    bool sqrt_mode = false;
    std::string round_mode;
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    // dst_type 是 GE DataType：DT_INT8=2、DT_INT16=6、DT_INT4=29（见 CANN graph/c_types.h：
    // C_DT_UINT8=4、C_DT_INT16=6，故 INT16 必须是 6 而非 4）
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, 6);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.5f);
    // AscendQuant 的 offset 不做取反（与 AscendAntiQuant 相反）
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 1.5f);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(round_mode, "Trunc");
}

// 场景2：无 attribute 键——五个属性均使用默认值，返回 SUCCESS
TEST(OnnxAscendQuantPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    float scale = 9.0f;
    float offset = 9.0f;
    bool sqrt_mode = true;
    std::string round_mode;
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, 2); // DT_INT8
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_mode);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(round_mode, "Round");
}

// 场景2：attribute 为空数组——同样取默认值
TEST(OnnxAscendQuantPluginTest, UseDefaultsWhenAttributeListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    std::string round_mode;
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(round_mode, "Round");
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, 2);
}

// 场景1：dst_type="INT4" → dtype=ge::DT_INT4（CANN graph/c_types.h 中取值为 29）
TEST(OnnxAscendQuantPluginTest, ParseDstTypeInt4)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":3,"s":"INT4"}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, 29);
}

// 场景4：dst_type 尾部空格被裁剪（迁移前的 find_last_not_of/erase 行为）
TEST(OnnxAscendQuantPluginTest, TrimTrailingSpacesOfDstType)
{
    ge::Operator op_src_int16 = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":3,"s":"INT16   "}]})");
    ge::Operator op_dest1 = CreateOperator("ascend_quant");
    int dst_type1 = -1;
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src_int16, op_dest1), domi::SUCCESS);
    EXPECT_EQ(op_dest1.GetAttr("dst_type", dst_type1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type1, 6);

    ge::Operator op_src_int4 = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":3,"s":"INT4 "}]})");
    ge::Operator op_dest2 = CreateOperator("ascend_quant");
    int dst_type2 = -1;
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src_int4, op_dest2), domi::SUCCESS);
    EXPECT_EQ(op_dest2.GetAttr("dst_type", dst_type2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type2, 29);
}

// 场景4：dst_type 只裁尾部空格，首部空格保留 → " INT16" 不匹配 → 默认 DT_INT8
TEST(OnnxAscendQuantPluginTest, LeadingSpaceOfDstTypeNotTrimmed)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":3,"s":" INT16"}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, 2);
}

// 场景4：dst_type 为空串 / 全空格 / 缺 s 键（proto3 省略空串）→ 默认 DT_INT8，且不返回 FAILED
TEST(OnnxAscendQuantPluginTest, EmptyOrAllSpaceDstTypeKeepsDefault)
{
    ge::Operator op_src_empty = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":3,"s":""}]})");
    ge::Operator op_dest1 = CreateOperator("ascend_quant");
    int dst_type1 = -1;
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src_empty, op_dest1), domi::SUCCESS);
    EXPECT_EQ(op_dest1.GetAttr("dst_type", dst_type1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type1, 2);

    ge::Operator op_src_spaces = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":3,"s":"   "}]})");
    ge::Operator op_dest2 = CreateOperator("ascend_quant");
    int dst_type2 = -1;
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src_spaces, op_dest2), domi::SUCCESS);
    EXPECT_EQ(op_dest2.GetAttr("dst_type", dst_type2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type2, 2);

    ge::Operator op_src_no_s = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":3}]})");
    ge::Operator op_dest3 = CreateOperator("ascend_quant");
    int dst_type3 = -1;
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src_no_s, op_dest3), domi::SUCCESS);
    EXPECT_EQ(op_dest3.GetAttr("dst_type", dst_type3), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type3, 2);
}

// 场景4：dst_type 无 type 校验（误标为 INT 但带 s 字段仍生效）
TEST(OnnxAscendQuantPluginTest, DstTypeIgnoresAttributeType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":2,"s":"INT16"}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, 6);
}

// 场景4：同名属性重复时最后一个生效（迁移前无 break）；i 键缺省按 0 → sqrt_mode=false
TEST(OnnxAscendQuantPluginTest, LaterDuplicateAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1,"f":"0.5"},{"name":"scale","type":1,"f":"0.25"},)"
        R"({"name":"round_mode","type":3,"s":"Round"},{"name":"round_mode","type":3,"s":"Trunc"},)"
        R"({"name":"sqrt_mode","type":2,"i":1},{"name":"sqrt_mode","type":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    float scale = 0.0f;
    std::string round_mode;
    bool sqrt_mode = true;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.25f);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(round_mode, "Trunc");
    // sqrt_mode 是"只置 true"的赋值，最后一个属性缺 i 键（按 0）不满足条件，故仍为 true
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
}

// 场景4：round_mode 属性在但 s 键缺省（proto3 省略空串）→ 写出 ""，覆盖默认 "Round"
TEST(OnnxAscendQuantPluginTest, RoundModeMissingSKeyOverrideDefault)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"round_mode","type":3}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    std::string round_mode;
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(round_mode, "");
}

// 场景1（关键）：框架给出的属性 JSON 对单值字符串（"s"）按 protobuf CEscape 转义后再 JSON 转义，
// 插件必须还原成原始字节才与迁移前的 attr.s() 等价。本用例喂入的是框架实机形态的文本：
// 原始 protobuf 字符串 a\b"c<LF>d<TAB>~ → JSON 文本 "a\\\\b\\\"c\\nd\\t~" → 解析得到 CEscape
// 文本 a\\b\"c\nd\t~ → 还原为原始字符串。若漏还原，反斜杠/引号/控制字符会多转义一层。
TEST(OnnxAscendQuantPluginTest, UnescapeRoundModeFromFrameworkEscapedString)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"round_mode","type":3,"s":"a\\\\b\\\"c\\nd\\t~"}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    std::string round_mode;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(round_mode, "a\\b\"c\nd\t~");
}

// 场景4：type 不符按缺失处理——scale 误标为 INT、round_mode 误标为 INT 均不生效
TEST(OnnxAscendQuantPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":2,"i":3},{"name":"offset","type":3,"s":"2.0"},)"
        R"({"name":"round_mode","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    float scale = -1.0f;
    float offset = -1.0f;
    std::string round_mode;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(round_mode, "Round");
}

// 场景1：负的 scale/offset 原样透传（无范围校验）
TEST(OnnxAscendQuantPluginTest, ParseNegativeScaleAndOffset)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1,"f":"-0.75"},{"name":"offset","type":1,"f":"-3"}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    float scale = 0.0f;
    float offset = 0.0f;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, -0.75f);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, -3.0f);
}

// 场景4：sqrt_mode 无 type 校验且只判 i != 0（负值/其它类型带 i 均视为 true）
TEST(OnnxAscendQuantPluginTest, SqrtModeIgnoresTypeAndSign)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sqrt_mode","type":5,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant");
    bool sqrt_mode = false;

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
}

// 场景3：非法 attribute JSON（语法错误）→ FAILED
TEST(OnnxAscendQuantPluginTest, ReturnFailedWhenJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"scale","type":1,"f":"0.5"},)");
    ge::Operator op_dest = CreateOperator("ascend_quant");

    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::FAILED);
}

// 场景3：f 载荷不是合法数字（含尾随字符 / 全空格）→ FAILED（解耦后新增的解析失败分支）
TEST(OnnxAscendQuantPluginTest, ReturnFailedWhenFloatPayloadInvalid)
{
    ge::Operator op_src_tail = CreateSourceOperator(R"({"attribute":[{"name":"scale","type":1,"f":"1.0x"}]})");
    ge::Operator op_dest1 = CreateOperator("ascend_quant");
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src_tail, op_dest1), domi::FAILED);

    ge::Operator op_src_blank = CreateSourceOperator(R"({"attribute":[{"name":"offset","type":1,"f":" "}]})");
    ge::Operator op_dest2 = CreateOperator("ascend_quant");
    EXPECT_EQ(domi::ParseParamsAscendQuant(op_src_blank, op_dest2), domi::FAILED);
}

TEST(OnnxAscendQuantPluginTest, FormatsDestinationDescriptorsDespiteNameAttributes)
{
    for (size_t name_count : {0U, 3U}) {
        SCOPED_TRACE(name_count);
        auto op_src = CreateSourceOperator(R"({"attribute":[]})");
        auto op_dest = CreateOperator("ascend_quant");
        op_dest.DynamicInputRegister("x", 2);
        op_dest.DynamicOutputRegister("y", 2);
        ge::TensorDesc desc(ge::Shape({1, 2, 3, 4}), ge::FORMAT_NHWC, ge::DT_FLOAT);
        desc.SetOriginFormat(ge::FORMAT_NHWC);
        for (uint32_t i = 0; i < 2; ++i) {
            ASSERT_EQ(op_dest.UpdateInputDesc(i, desc), ge::GRAPH_SUCCESS);
            ASSERT_EQ(op_dest.UpdateOutputDesc(i, desc), ge::GRAPH_SUCCESS);
        }
        const std::vector<ge::AscendString> names(name_count, ge::AscendString("ignored"));
        op_dest.SetAttr("input", names);
        op_dest.SetAttr("output", names);

        ASSERT_EQ(domi::ParseParamsAscendQuant(op_src, op_dest), domi::SUCCESS);
        for (uint32_t i = 0; i < 2; ++i) {
            EXPECT_EQ(op_dest.GetInputDesc(i).GetFormat(), ge::FORMAT_NCHW);
            EXPECT_EQ(op_dest.GetInputDesc(i).GetOriginFormat(), ge::FORMAT_NCHW);
            EXPECT_EQ(op_dest.GetOutputDesc(i).GetFormat(), ge::FORMAT_NCHW);
            EXPECT_EQ(op_dest.GetOutputDesc(i).GetOriginFormat(), ge::FORMAT_NCHW);
        }
    }
}

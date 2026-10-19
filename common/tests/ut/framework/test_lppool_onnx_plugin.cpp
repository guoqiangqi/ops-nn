/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/lppool_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectInt64Attr(const ge::Operator& op_dest, const char* name, int64_t expect)
{
    int64_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectInt64VecAttr(const ge::Operator& op_dest, const char* name, const std::vector<int64_t>& expect)
{
    std::vector<int64_t> value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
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

// 场景1：2D 全属性正常解析——ksize/strides 改写为 [1,1,h,w]/[1,1,sh,sw]，pads 交错重排
// （[0,0,1,1]→[0,1,0,1]），auto_pad 映射为 padding_mode=SAME，dims=2、trans_2d=false、p=1
TEST(OnnxLpPoolPluginTest, Parse2DAttributesAllSet)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"auto_pad","type":3,"s":"SAME_UPPER"},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[2,3]},)"
                                               R"({"name":"strides","type":7,"ints":[2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[0,0,1,1]},)"
                                               R"({"name":"p","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("lppool");

    EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64VecAttr(op_dest, "ksize", {1, 1, 2, 3});
    ExpectInt64VecAttr(op_dest, "strides", {1, 1, 2, 2});
    ExpectInt64VecAttr(op_dest, "pads", {0, 1, 0, 1});
    ExpectStringAttr(op_dest, "padding_mode", "SAME");
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectInt32Attr(op_dest, "p", 1);
    ExpectStringAttr(op_dest, "name", "src");
}

// 场景2：仅 kernel_shape（可选属性全缺）——auto_pad 默认 NOTSET→CALCULATED，strides 补
// {1,1,1,1}、pads 补 {0,0,0,0}，p 取默认 2
TEST(OnnxLpPoolPluginTest, UseDefaultsWhenOptionalAttributesMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("lppool");

    EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64VecAttr(op_dest, "ksize", {1, 1, 2, 2});
    ExpectInt64VecAttr(op_dest, "strides", {1, 1, 1, 1});
    ExpectInt64VecAttr(op_dest, "pads", {0, 0, 0, 0});
    ExpectStringAttr(op_dest, "padding_mode", "CALCULATED");
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectInt32Attr(op_dest, "p", 2);
}

// 场景4：1D 提升为 2D——dims(1→2)、trans_2d=true 对改写公式生效：
// ksize [3]→[1,1,3,1]、strides [2]→[1,1,2,1]、pads [1,1]→[1,1,0,0]
TEST(OnnxLpPoolPluginTest, Parse1DAttributesKeepsTrans2d)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"auto_pad","type":3,"s":"VALID"},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3]},)"
                                               R"({"name":"strides","type":7,"ints":[2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,1]},)"
                                               R"({"name":"p","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("lppool");

    EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64VecAttr(op_dest, "ksize", {1, 1, 3, 1});
    ExpectInt64VecAttr(op_dest, "strides", {1, 1, 2, 1});
    ExpectInt64VecAttr(op_dest, "pads", {1, 1, 0, 0});
    ExpectStringAttr(op_dest, "padding_mode", "VALID");
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectBoolAttr(op_dest, "trans_2d", true);
}

// 场景4：3D 原样透传——length==3 不进入改写分支，ksize/strides 保持 3 元素；
// pads 6 元素交错重排 [1,2,3,4,5,6]→[1,4,2,5,3,6]；dims=3、trans_2d=false
TEST(OnnxLpPoolPluginTest, Parse3DAttributesPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"auto_pad","type":3,"s":"SAME_LOWER"},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[2,2,2]},)"
                                               R"({"name":"strides","type":7,"ints":[1,1,1]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4,5,6]}]})");
    ge::Operator op_dest = CreateOperator("lppool");

    EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64VecAttr(op_dest, "ksize", {2, 2, 2});
    ExpectInt64VecAttr(op_dest, "strides", {1, 1, 1});
    ExpectInt64VecAttr(op_dest, "pads", {1, 4, 2, 5, 3, 6});
    ExpectStringAttr(op_dest, "padding_mode", "SAME");
    ExpectInt64Attr(op_dest, "dims", 3);
    ExpectBoolAttr(op_dest, "trans_2d", false);
}

// 场景1/4：auto_pad 映射表全量——NOTSET→CALCULATED、SAME_UPPER/SAME_LOWER→SAME、VALID→VALID
TEST(OnnxLpPoolPluginTest, ParseAutoPadMapping)
{
    struct Case {
        const char* auto_pad;
        const char* padding_mode;
    };
    const Case cases[] = {{"NOTSET", "CALCULATED"}, {"SAME_UPPER", "SAME"}, {"SAME_LOWER", "SAME"}, {"VALID", "VALID"}};
    for (const auto& c : cases) {
        const std::string attrs = std::string(R"({"attribute":[{"name":"auto_pad","type":3,"s":")") + c.auto_pad +
                                  R"("},{"name":"kernel_shape","type":7,"ints":[2,2]}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("lppool");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", c.padding_mode);
    }
}

// 场景3：auto_pad 不在映射表内 → FAILED——未知取值（"SAME"）、大小写不符（"notset"）、
// s 键缺省（proto3 省略空串 → ""）、type 误标为非 STRING 且无 s 键（无 type 校验，按 s 缺失取 ""）
TEST(OnnxLpPoolPluginTest, ReturnFailedWhenAutoPadNotInMapping)
{
    ge::Operator op_dest = CreateOperator("lppool");

    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"auto_pad","type":3,"s":"SAME"},)"
                                                   R"({"name":"kernel_shape","type":7,"ints":[2,2]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"auto_pad","type":3,"s":"notset"},)"
                                                   R"({"name":"kernel_shape","type":7,"ints":[2,2]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"auto_pad","type":3},)"
                                                   R"({"name":"kernel_shape","type":7,"ints":[2,2]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"auto_pad","type":7,"ints":[1]},)"
                                                   R"({"name":"kernel_shape","type":7,"ints":[2,2]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
}

// 场景3：kernel_shape 缺失 / 空 / 长度非法 → FAILED——无 attribute 键、空数组、attribute 非数组、
// ints 空列表、4 元素、type 误标为 INT 且无 ints 键（无 type 校验 → 空列表）；
// 以及同名 kernel_shape 两次出现时**追加而非覆盖**（2+2=4 元素）→ FAILED
TEST(OnnxLpPoolPluginTest, ReturnFailedWhenKernelShapeMissingOrInvalidDims)
{
    ge::Operator op_dest = CreateOperator("lppool");

    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2,2,2]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":2,"i":2}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"kernel_shape","type":7,"ints":[3,3]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
}

// 场景3/4：pads 奇数长度 → FAILED（在属性遍历阶段即返回，早于 dims 校验）；
// pads 空列表（长度 0，偶数）→ 合法，后续补零为 {0,0,0,0}
TEST(OnnxLpPoolPluginTest, ParityOfPadsListLength)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"pads","type":7,"ints":[1,2,3]}]})");
        ge::Operator op_dest = CreateOperator("lppool");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"pads","type":7,"ints":[]}]})");
        ge::Operator op_dest = CreateOperator("lppool");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
        ExpectInt64VecAttr(op_dest, "pads", {0, 0, 0, 0});
    }
}

// 场景4：proto3 零值缺键与"不生效属性"——p 属性存在但 i 键缺省 → 0（不是默认 2）；
// p 为负值原样透传（无范围校验）；ceil_mode / dilations 仅告警、不写出、不影响结果
TEST(OnnxLpPoolPluginTest, ParseZeroIntKeysAndIgnoredCeilModeDilations)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"ceil_mode","type":2,"i":1},)"
                                                   R"({"name":"dilations","type":7,"ints":[3,3]},)"
                                                   R"({"name":"p","type":2}]})");
        ge::Operator op_dest = CreateOperator("lppool");
        std::string ceil_mode;
        int32_t dilations = 0;

        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "p", 0);
        EXPECT_EQ(op_dest.GetAttr("ceil_mode", ceil_mode), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"p","type":2,"i":-3}]})");
        ge::Operator op_dest = CreateOperator("lppool");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "p", -3);
    }
}

// 场景1/4：无关属性忽略、且不写出额外属性——auto_pad 改名为 padding_mode（不写 "auto_pad"），
// 未知属性 alpha 不落盘；original_type 恒为 ai.onnx::11::LpPool
TEST(OnnxLpPoolPluginTest, OnlyExpectedAttributesWrittenAndUnknownIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"alpha","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("lppool");
    std::string str_value;
    float float_value = 0.0f;

    EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("auto_pad", str_value), ge::GRAPH_FAILED); // 只写映射后的 padding_mode
    EXPECT_EQ(op_dest.GetAttr("alpha", float_value), ge::GRAPH_FAILED);
    ExpectStringAttr(op_dest, "padding_mode", "CALCULATED");
    ExpectStringAttr(op_dest, "original_type", "ai.onnx::11::LpPool");
    ExpectStringAttr(op_dest, "name", "src");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 固定注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3：非法 attribute JSON——截断/语法错误，或 INTS 元素非整数（nlohmann 类型异常）→ FAILED
TEST(OnnxLpPoolPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("lppool");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"kernel_shape","type":7,"ints":["2","2"]}]})");
        EXPECT_EQ(domi::ParseParamsLpPool(op_src, op_dest), domi::FAILED);
    }
    // 头部注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

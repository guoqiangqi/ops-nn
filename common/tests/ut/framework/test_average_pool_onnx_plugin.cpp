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
 * 用例说明：AveragePool onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/average_pool_onnx_plugin.cpp（迁移前函数名 domi::ParseParamsAveragePool，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsAveragePool(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_average_pool_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/average_pool_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsAveragePool / AvgUpdateAttrFromOnnx /
 * AvgMaybeChangeAttr）：
 *   - 无条件写 original_type（"ai.onnx::11::AveragePool"）、DynamicInputRegister("x",1)/
 *     DynamicOutputRegister("y",1)（固定常量注册，先于属性解析，成功与失败路径均可断言）；
 *   - auto_pad（仅 type=STRING，即 JSON type=3）：取 s 键（缺省按 "" 即 proto3 省略空串）；
 *     SAME_LOWER 仅告警不拦截；映射表 NOTSET→CALCULATED、SAME_UPPER/SAME_LOWER→SAME、
 *     VALID→VALID；**未知值 / 空串经 std::map::operator[] 静默映射为 ""，不失败**；
 *   - ceil_mode（仅 type=INT，即 JSON type=2）：写同名属性 ceil_mode（int64），i 键缺省按 0；
 *   - count_include_pad（仅 type=INT）：写属性 "exclusive"（int64，原值透传，不改名不改值），
 *     i 键缺省按 0；
 *   - kernel_shape（仅 type=INTS，即 JSON type=7）：按序追加全部元素；**必选**——缺失 / type
 *     不符（按缺失处理）/ 空 ints 列表 → dims=0 → FAILED；长度必须为 1/2/3，否则 FAILED；
 *   - strides（仅 type=INTS）：按序追加；缺失时按 dims 补默认（2D→{1,1,1,1}、3D→{1,1,1}）；
 *     2D 时经 [1,1,h,w] 重排（1D 输入追加尾 1 → [1,1,k,1]）；
 *   - pads（仅 type=INTS）：奇数长度 → FAILED；按 [begin..., end...] 交错重排（ints[i] 与
 *     ints[i+len/2]）；缺失时补 {0,0,0,0}/{0,0,0,0,0,0}；trans_2d（1D 输入）时只保留前两个
 *     元素（value[2]/value[3] 置 0，如 pads=[1,2] → [1,2,0,0]）；
 *   - dims==1 时提升为 2 并写 trans_2d=true（1D 池化走 2D + Squeeze 语义）；
 *   - 负数/任意值原样透传，**无范围校验**（kernel_shape/strides/pads/ceil_mode 均为原值）；
 *   - 写出属性：ksize/strides/pads（vector<int64_t>）、dims（int64）、ceil_mode（int64）、
 *     exclusive（int64）、trans_2d（bool）、padding_mode（string）、name（GetOpName(op_src)）；
 *   - 无 attribute 键 / attribute 非数组 / 空数组：kernel_shape 缺失 → FAILED；
 *   - 非法 attribute JSON（语法错误，或 ints 中出现非整数触发 nlohmann 异常）→ FAILED。
 *
 * 覆盖边界说明：本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc），全部属性语义
 * 来自 op_src 的 "attribute" JSON 字符串，UT 可完整覆盖；迁移前 node == nullptr → FAILED 的
 * 分支在迁移后签名（const ge::Operator&）下不可能触发，不在覆盖范围。拆图函数
 * ParseOpToGraphAveragePool 不在本次迁移范围，UT 不覆盖。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/average_pool_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt64Attr(const ge::Operator& op_dest, const char* name, int64_t expect)
{
    int64_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectInt64ListAttr(const ge::Operator& op_dest, const char* name, const std::vector<int64_t>& expect)
{
    std::vector<int64_t> value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectStringAttr(const ge::Operator& op_dest, const char* name, const std::string& expect)
{
    std::string value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectBoolAttr(const ge::Operator& op_dest, const char* name, bool expect)
{
    bool value = !expect;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析（2D）——kernel_shape/strides/pads/ceil_mode/count_include_pad/auto_pad 全部生效；
// kernel_shape/strides 经 [1,1,h,w] 重排，pads 经 [begin..., end...] 交错重排，count_include_pad
// 原名写为 "exclusive"，name 取 op_src 名
TEST(OnnxAveragePoolPluginTest, Parse2DAttributesAllSet)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,3]},)"
                                               R"({"name":"strides","type":7,"ints":[1,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4]},)"
                                               R"({"name":"ceil_mode","type":2,"i":1},)"
                                               R"({"name":"count_include_pad","type":2,"i":1},)"
                                               R"({"name":"auto_pad","type":3,"s":"SAME_UPPER"}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectInt64Attr(op_dest, "ceil_mode", 1);
    ExpectInt64Attr(op_dest, "exclusive", 1);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectStringAttr(op_dest, "padding_mode", "SAME");
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 2, 3}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 2}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{1, 3, 2, 4}));
    ExpectStringAttr(op_dest, "name", "src");
    ExpectStringAttr(op_dest, "original_type", "ai.onnx::11::AveragePool");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 固定注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景2：可选属性全部缺失（仅 kernel_shape）——strides/pads 补默认、ceil_mode=0、exclusive=0、
// trans_2d=false、padding_mode 取 auto_pad 初值 NOTSET 的映射 CALCULATED
TEST(OnnxAveragePoolPluginTest, UseDefaultsWhenOptionalAttributesMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectInt64Attr(op_dest, "ceil_mode", 0);
    ExpectInt64Attr(op_dest, "exclusive", 0);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectStringAttr(op_dest, "padding_mode", "CALCULATED");
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 2, 2}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{0, 0, 0, 0}));
}

// 场景1/4：一元属性（1D 输入）——kernel_shape/strides 一元时按 [1,1,k,1] 重排（追加尾 1）、
// dims 提升为 2 且 trans_2d=true；strides 缺失时仍按 dims 补 {1,1,1,1}
TEST(OnnxAveragePoolPluginTest, Parse1DAttributesSetTrans2d)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3]},)"
                                               R"({"name":"strides","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectBoolAttr(op_dest, "trans_2d", true);
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 3, 1}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 2, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{0, 0, 0, 0}));
}

// 场景1：3D（kernel_shape 三元）——dims=3，ksize/strides/pads 按 3D 语义不重排；
// pads 仍按 [begin..., end...] 逐元素交错重排（迁移前对任意偶数长度都如此处理）
TEST(OnnxAveragePoolPluginTest, Parse3DAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2,2]},)"
                                               R"({"name":"strides","type":7,"ints":[1,1,1]},)"
                                               R"({"name":"pads","type":7,"ints":[1,1,1,2,2,2]},)"
                                               R"({"name":"ceil_mode","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 3);
    ExpectInt64Attr(op_dest, "ceil_mode", 1);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{2, 2, 2}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{1, 2, 1, 2, 1, 2}));
}

// 场景4：1D + pads 二元素（[begin, end]）——交错重排得 [1,2]，再经 transform_2d 分支只保留
// 前两个元素（value[2]/value[3] 置 0）→ [1,2,0,0]
TEST(OnnxAveragePoolPluginTest, Parse1DPadsKeepsBeginEndOnly)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2]}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "trans_2d", true);
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{1, 2, 0, 0}));
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 3, 1}));
}

// 场景1/4：auto_pad 字符串映射——SAME_LOWER→SAME（仅告警）、VALID→VALID、未知值→""（map::operator[]）、
// s 键缺省（proto3 省略空串）→""；均不返回 FAILED
TEST(OnnxAveragePoolPluginTest, ParseAutoPadMapping)
{
    const char* kKernelShape = R"({"name":"kernel_shape","type":7,"ints":[2,2]})";

    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3,"s":"SAME_LOWER"}]})");
        ge::Operator op_dest = CreateOperator("avgpool");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "SAME");
    }
    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3,"s":"VALID"}]})");
        ge::Operator op_dest = CreateOperator("avgpool");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "VALID");
    }
    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3,"s":"PICK_UNKNOWN"}]})");
        ge::Operator op_dest = CreateOperator("avgpool");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "");
    }
    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3}]})");
        ge::Operator op_dest = CreateOperator("avgpool");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "");
    }
}

// 场景4：proto3 零值缺键与空 ints 列表——ceil_mode/count_include_pad 有 type 无 i → 0；
// strides/pads 有 type 无 ints（空列表）→ 按缺失补默认值
TEST(OnnxAveragePoolPluginTest, ParseZeroIntKeysAndEmptyIntsLists)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"ceil_mode","type":2},)"
                                               R"({"name":"count_include_pad","type":2},)"
                                               R"({"name":"strides","type":7},)"
                                               R"({"name":"pads","type":7}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ceil_mode", 0);
    ExpectInt64Attr(op_dest, "exclusive", 0);
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{0, 0, 0, 0}));
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 2, 2}));
}

// 场景4：属性 type 与声明不符按缺失处理——strides 误标 INT、pads 误标 FLOAT、auto_pad 误标 INT、
// ceil_mode 误标 INTS、count_include_pad 误标 STRING，均不参与解析（保默认值）
TEST(OnnxAveragePoolPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"strides","type":2,"i":5},)"
                                               R"({"name":"pads","type":1,"f":"1"},)"
                                               R"({"name":"auto_pad","type":2,"s":"SAME_UPPER"},)"
                                               R"({"name":"ceil_mode","type":7,"ints":[1]},)"
                                               R"({"name":"count_include_pad","type":3,"s":"1"}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{0, 0, 0, 0}));
    ExpectStringAttr(op_dest, "padding_mode", "CALCULATED");
    ExpectInt64Attr(op_dest, "ceil_mode", 0);
    ExpectInt64Attr(op_dest, "exclusive", 0);
}

// 场景4：负值边界——迁移前对 kernel_shape/strides/pads/ceil_mode 无任何范围校验，原值透传
TEST(OnnxAveragePoolPluginTest, ParseNegativeValuesWithoutValidation)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[-2,-2]},)"
                                               R"({"name":"pads","type":7,"ints":[-1,-2,-3,-4]},)"
                                               R"({"name":"ceil_mode","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, -2, -2}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{-1, -3, -2, -4}));
    ExpectInt64Attr(op_dest, "ceil_mode", -1);
}

// 场景3/4：kernel_shape 缺失/非法 → FAILED（保持迁移前"必选属性 + 长度 1/2/3"判定）：
// 空属性数组、无 attribute 键、attribute 非数组、type 非 INTS（按缺失处理）、空 ints 列表、长度 4
TEST(OnnxAveragePoolPluginTest, ReturnFailedWhenKernelShapeMissingOrInvalid)
{
    ge::Operator op_dest = CreateOperator("avgpool");

    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"kernel_shape"}})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1]}]})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":2,"i":2}]})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[]}]})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2,2,2]}]})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
}

// 场景3：pads 奇数长度 → FAILED（迁移前 OP_LOGE 后返回 FAILED，与 kernel_shape 是否合法无关）
TEST(OnnxAveragePoolPluginTest, ReturnFailedWhenPadsOddLength)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("avgpool");

    EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON——截断/语法错误，或 ints 中出现非整数（nlohmann 类型异常）→ FAILED
TEST(OnnxAveragePoolPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("avgpool");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"kernel_shape","type":7,"ints":["2","2"]}]})");
        EXPECT_EQ(domi::ParseParamsAveragePool(op_src, op_dest), domi::FAILED);
    }
    // 头部注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

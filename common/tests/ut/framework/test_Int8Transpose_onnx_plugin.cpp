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
 * 用例说明：Int8Transpose onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsInt8Transpose(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - axes：仅 INTS(7) 属性 "axes"，逐元素入 vector<int64>；无负值归一、无长度校验、
 *     同名属性重复出现为追加；缺失 / 类型不符 / 空列表 → 空列表；
 *   - axes 以 int64 张量写出（dims={元素个数}，空列表时 dims={0}、字节数为 0）；
 *   - name 取 op_src 名称（迁移前为 node->name()）；
 *   - original_type = "ai.onnx::11::Int8Transpose"；非法 attribute JSON → FAILED。
 * 校验方式说明：axes 由真实 ge::Tensor 承载（SetAttr/GetAttr 往返保留数据与 Shape），用例断言
 * "属性存在 + dtype == DT_INT64 + 字节数（元素个数 * 8）+ 逐元素数值（memcpy 读回）"；
 * 空列表为空张量；负值与超 int32 范围值按 int64 原样保留（不归一化、不截断）。
 * 转置语义的正确性由 om 精度用例（迁移前后两轮 om 比对）覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_Int8Transpose_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../../src/framework/Int8Transpose_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// axes 为 int64 张量：校验属性存在、dtype、字节数（= 元素个数 * 8）并逐元素读回数值
void ExpectAxesTensor(ge::Operator& op_dest, const std::vector<int64_t>& expect)
{
    ge::Tensor axes;
    ASSERT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes.GetTensorDesc().GetDataType(), ge::DT_INT64);
    ASSERT_EQ(axes.GetSize(), expect.size() * sizeof(int64_t));
    if (expect.empty()) {
        return;
    }
    ASSERT_NE(axes.GetData(), nullptr);
    std::vector<int64_t> values(expect.size());
    std::memcpy(values.data(), axes.GetData(), expect.size() * sizeof(int64_t));
    EXPECT_EQ(values, expect);
}
} // namespace

// 场景1：正常解析——axes [0,2,1]（3 元素，24 字节）；同时校验 name/original_type
TEST(OnnxInt8TransposePluginTest, ParseAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0,2,1]}]})");
    ge::Operator op_dest = CreateOperator("int8_transpose");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {0, 2, 1});
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8Transpose");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2); // 固定注册 2 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景2：axes 缺失（空属性数组）→ 空列表：仍写出 axes 张量（dims={0}，0 字节）
TEST(OnnxInt8TransposePluginTest, AxesMissingKeepsEmptyTensor)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("int8_transpose");

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {});
}

// 场景2：无 "attribute" 键 → 同缺失处理，写出空 int64 张量
TEST(OnnxInt8TransposePluginTest, NoAttributeKeyWritesEmptyTensor)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("int8_transpose");

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {});
}

// 场景4：axes 类型不符（FLOATS）→ 按缺失处理，写出空 int64 张量
TEST(OnnxInt8TransposePluginTest, IgnoreAxesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":6,"floats":[1.0,0.0]}]})");
    ge::Operator op_dest = CreateOperator("int8_transpose");

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {});
}

// 场景4：axes 为空列表（proto3 省略零值）→ 空张量
TEST(OnnxInt8TransposePluginTest, EmptyAxesListKeepsEmptyTensor)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("int8_transpose");

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {});
}

// 场景1：负值透传（ONNX Transpose 允许负 perm，插件不归一化、不校验）
TEST(OnnxInt8TransposePluginTest, ParseNegativeAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[-1,0,-1]}]})");
    ge::Operator op_dest = CreateOperator("int8_transpose");

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {-1, 0, -1});
}

// 场景4：同名 axes 属性重复出现为追加（2 + 1 = 3 元素，24 字节）
TEST(OnnxInt8TransposePluginTest, DuplicateAxesAttributesAppend)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1,0]},{"name":"axes","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("int8_transpose");

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {1, 0, 2});
}

// 场景4：超出 int32 范围的轴值按 int64 保留（不被截断，1 元素 8 字节）
TEST(OnnxInt8TransposePluginTest, ParseLargeAxesValueKeepsInt64)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest = CreateOperator("int8_transpose");

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::SUCCESS);
    ExpectAxesTensor(op_dest, {4294967296LL}); // 超出 int32 范围，按 int64 保留不截断
}

// 场景3：非法 attribute JSON → FAILED（original_type 已先写出，与迁移前顺序一致）
TEST(OnnxInt8TransposePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("int8_transpose");
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsInt8Transpose(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8Transpose");
    // 注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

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
 * 用例说明：SparseToDense onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/sparse_to_dense_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsSparseToDense，迁移后保持同名，UT 直接调用
 * domi::ParseParamsSparseToDense(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_sparse_to_dense_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/sparse_to_dense_onnx_plugin.cpp"
 * （本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsSparseToDense）：
 *   - validate_indices（**无 type 校验**，只按属性名匹配）：迁移前 attr.i() 按 != 0 折算 bool，
 *     写出 op_dest 属性 validate_indices（bool，恒写出）；非 INT 类型属性在 protobuf 中
 *     i 字段未设置 → 0 → false，解耦后对应"有 i 键取 i，无 i 键取 0"；
 *   - validate_indices 缺失 / 无 attribute 键 / 空数组：SUCCESS + false（默认值）；
 *   - 负值（如 -1）按 != 0 折算为 true（迁移前不做范围校验）；
 *   - 同名属性重复出现时后出现者生效（顺序遍历、直接覆盖）；
 *   - 写出属性只有 validate_indices（bool），不写 name / original_type 等；
 *   - 非法 attribute JSON → FAILED（迁移前无此分支，protobuf 由框架保证；迁移后显式判失败）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 迁移前 reinterpret_cast -> node == nullptr → FAILED 的分支在迁移后签名
 *     （const ge::Operator&）下不可能触发，不在覆盖范围；
 *   - 本插件不读取输入数据（SparseToDense 的 indices/values/dense_shape 由框架按算子原型
 *     挂载），UT 只覆盖属性解析语义。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../src/framework/sparse_to_dense_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectBoolAttr(const ge::Operator& op_dest, const char* name, bool expect)
{
    bool value = !expect;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——validate_indices=1（INT）→ 写出 bool true
TEST(OnnxSparseToDensePluginTest, ParseValidateIndicesTrue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("sparse_to_dense");

    EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "validate_indices", true);
}

// 场景1：正常解析——validate_indices=0 → 写出 bool false
TEST(OnnxSparseToDensePluginTest, ParseValidateIndicesFalse)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("sparse_to_dense");

    EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "validate_indices", false);
}

// 场景2：默认值——属性缺失（无 attribute 键 / 空数组）→ SUCCESS + false，且属性仍被写出
TEST(OnnxSparseToDensePluginTest, UseDefaultFalseWhenAttributeMissing)
{
    {
        ge::Operator op_src = CreateOperator("src"); // 完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("sparse_to_dense");
        EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "validate_indices", false);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("sparse_to_dense");
        EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "validate_indices", false);
    }
}

// 场景4：proto3 零值缺键——属性在但 i 键缺省 → 按 0 处理 → false（**不**回落"属性不存在"以外的语义）
TEST(OnnxSparseToDensePluginTest, ParseZeroWhenIFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":2}]})");
    ge::Operator op_dest = CreateOperator("sparse_to_dense");

    EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "validate_indices", false);
}

// 场景4：迁移前**无 type 校验**——只按属性名匹配：
//   type=1(FLOAT) 但带 "i":2 → 仍按 i 取值 → true；
//   type=1(FLOAT) 只带 f 键（无 i 键）→ 等价 protobuf i 字段未设置 → 0 → false
TEST(OnnxSparseToDensePluginTest, ParseWithoutTypeCheck)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":1,"i":2}]})");
        ge::Operator op_dest = CreateOperator("sparse_to_dense");
        EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "validate_indices", true);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":1,"f":"1.0"}]})");
        ge::Operator op_dest = CreateOperator("sparse_to_dense");
        EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "validate_indices", false);
    }
}

// 场景4：边界——负值按 != 0 折算：i=-1 → true（迁移前不做范围校验）
TEST(OnnxSparseToDensePluginTest, ParseNegativeValueAsTrue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("sparse_to_dense");

    EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "validate_indices", true);
}

// 场景1/4：同名属性重复出现——顺序遍历、直接覆盖，后出现者生效（1 → 0）
TEST(OnnxSparseToDensePluginTest, LastDuplicateWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":2,"i":1},)"
                                               R"({"name":"validate_indices","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("sparse_to_dense");

    EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "validate_indices", false);
}

// 场景2：只写 validate_indices——不写 name / original_type 等属性
TEST(OnnxSparseToDensePluginTest, WriteOnlyValidateIndices)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("sparse_to_dense");

    EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::SUCCESS);
    std::string str_value;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON——返回 FAILED（且不写 validate_indices）
TEST(OnnxSparseToDensePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("sparse_to_dense");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"validate_indices","type":2,"i":1})");
        EXPECT_EQ(domi::ParseParamsSparseToDense(op_src, op_dest), domi::FAILED);
    }
    bool bool_value = true;
    EXPECT_EQ(op_dest.GetAttr("validate_indices", bool_value), ge::GRAPH_FAILED);
}

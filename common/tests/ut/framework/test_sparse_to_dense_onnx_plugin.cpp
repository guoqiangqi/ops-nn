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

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
 * 用例说明：Int8GivenIntTensorFill onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名
 * domi::ParseParamsInt8GivenIntTensorFill(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - "values" 属性（无 type 校验！）：ints 列表逐元素入 vector<int32>（int64→int32 截断，
 *     同名属性重复出现为追加）；"shape" 属性（无 type 校验）入 vector<int64>；
 *   - values 为空 → FAILED（无论 shape 是否存在、JSON 是否合法）；
 *   - shape 为空（缺失 / 空列表 / 类型不符）→ dims = {values 元素个数}；
 *   - 写出唯一属性 "value" = ge::Tensor（DT_INT32，shape = dims，字节数 = 元素个数 * 4，
 *     元素值原样携带）；不写 name，无 original_type；
 *   - 非法 attribute JSON → FAILED。
 * 校验方式说明：value 由真实 ge::Tensor 承载（SetAttr/GetAttr 往返保留数据与 Shape），用例按
 * "属性存在 + dtype == DT_INT32 + Shape == dims + 字节数 + 逐元素数值（memcpy 读回）"校验。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_int8_giveint_tensorfill_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../../src/framework/int8_giveint_tensorfill_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// value 为 int32 张量：校验属性存在、dtype、Shape、字节数，并逐元素读回数值
void ExpectValueTensor(ge::Operator& op_dest, const std::vector<int64_t>& expect_dims,
                       const std::vector<int32_t>& expect_values)
{
    ge::Tensor value;
    ASSERT_EQ(op_dest.GetAttr("value", value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(value.GetTensorDesc().GetShape().GetDims(), expect_dims);
    ASSERT_EQ(value.GetSize(), expect_values.size() * sizeof(int32_t));
    ASSERT_NE(value.GetData(), nullptr);
    std::vector<int32_t> values(expect_values.size());
    std::memcpy(values.data(), value.GetData(), expect_values.size() * sizeof(int32_t));
    EXPECT_EQ(values, expect_values);
}
} // namespace

// 场景1：正常解析——values [1..6] + shape [2,3] → int32 张量 6 元素（24 字节）
TEST(OnnxInt8GivenIntTensorFillPluginTest, ParseValuesAndShape)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"values","type":7,"ints":[1,2,3,4,5,6]},)"
                                               R"({"name":"shape","type":7,"ints":[2,3]}]})");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, {2, 3}, {1, 2, 3, 4, 5, 6});
}

// 场景2：shape 缺失 → dims 回退为 {values 元素个数}，仍为 int32 张量
TEST(OnnxInt8GivenIntTensorFillPluginTest, ParseValuesWithoutShape)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"values","type":7,"ints":[7,8,9]}]})");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, {3}, {7, 8, 9});
}

// 场景2：shape 为空列表（proto3 省略零值）→ 同样回退为 {values 元素个数}
TEST(OnnxInt8GivenIntTensorFillPluginTest, EmptyShapeListFallsBackToValuesCount)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"values","type":7,"ints":[7,8]},{"name":"shape","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, {2}, {7, 8});
}

// 场景3：values 缺失（只有 shape）→ FAILED，且不写 value 属性
TEST(OnnxInt8GivenIntTensorFillPluginTest, ReturnFailedWhenValuesMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("fill");
    ge::Tensor value;

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("value", value), ge::GRAPH_SUCCESS);
}

// 场景3：无 "attribute" 键（等价迁移前空 NodeProto 无 values）与空属性数组 → 均 FAILED
TEST(OnnxInt8GivenIntTensorFillPluginTest, ReturnFailedWhenAttributesEmpty)
{
    ge::Operator op_src_no_key = CreateOperator("src");
    ge::Operator op_dest_no_key = CreateOperator("fill");
    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src_no_key, op_dest_no_key), domi::FAILED);

    ge::Operator op_src_empty = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest_empty = CreateOperator("fill");
    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src_empty, op_dest_empty), domi::FAILED);
}

// 场景4：values 属性 type 不符（FLOATS）→ 无 type 校验但 ints 为空 → vals 为空 → FAILED
TEST(OnnxInt8GivenIntTensorFillPluginTest, ReturnFailedWhenValuesTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"values","type":6,"floats":[1.0,2.0]},)"
                                               R"({"name":"shape","type":7,"ints":[1,2]}]})");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::FAILED);
}

// 场景4：values 的 ints 为空列表 → FAILED（values 属性在但没有元素）
TEST(OnnxInt8GivenIntTensorFillPluginTest, ReturnFailedWhenValuesListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"values","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::FAILED);
}

// 场景4：shape 类型不符（FLOAT）→ 按空处理 → dims 回退 {values 元素个数}
TEST(OnnxInt8GivenIntTensorFillPluginTest, IgnoreShapeWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"values","type":7,"ints":[1,2,3]},{"name":"shape","type":1,"f":"6.0"}]})");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, {3}, {1, 2, 3});
}

// 场景1/4：负值与边界值（含 int32 极值）原样透传；同名 values 属性重复出现为追加
TEST(OnnxInt8GivenIntTensorFillPluginTest, ParseNegativeAndDuplicateValues)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"values","type":7,"ints":[-1,0,2147483647,-2147483648]},)"
        R"({"name":"values","type":7,"ints":[127]},{"name":"shape","type":7,"ints":[5,1]}]})");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, {5, 1}, {-1, 0, 2147483647, -2147483648, 127}); // 4 + 1 = 5 个 int32
}

// 场景3：非法 attribute JSON → FAILED
TEST(OnnxInt8GivenIntTensorFillPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("fill");

    EXPECT_EQ(domi::ParseParamsInt8GivenIntTensorFill(op_src, op_dest), domi::FAILED);
}

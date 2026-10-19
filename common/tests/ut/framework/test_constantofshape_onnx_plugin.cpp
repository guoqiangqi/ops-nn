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
 * 用例说明：ConstantOfShape onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/constantofshape_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsConstantOfShape，迁移后保持同名，UT 直接调用
 * domi::ParseParamsConstantOfShape(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_constantofshape_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/constantofshape_onnx_plugin.cpp"
 * （本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsConstantOfShape）：
 *   - 无条件写 original_type = "ai.onnx::11::ConstantOfShape"（字符串）；
 *     DynamicInputRegister("args",1) / DynamicOutputRegister("output",1) 为固定常量注册且先于属性
 *     解析，成功与失败路径均生效，UT 断言；
 *   - value（仅 type=TENSOR=4）：迁移前读 attr.t() 的 data_type → GetGeDataType →
 *     TensorDesc 的 DataType；值载荷字节数由 ParseTensorValue 的 switch 决定：
 *     只有 INT64/INT32/FLOAT/DOUBLE 会给出有效数据指针（进而张量 GetSize() 分别为
 *     8/4/4/8 字节），其余 dtype（含 FLOAT16/BF16）走 default → 数据指针为空 →
 *     张量 GetSize() 为 0（dtype 仍按 data_type 推出，如 BF16 → DT_BF16）；
 *     data_type 为 0/超范围时 dtype 落 DT_UNDEFINED 且 size 为 0；
 *   - value 属性缺失 / type 不符（如误标 INT=2，即使带有张量载荷也不参与解析）→ 保留初始
 *     TensorDesc（DT_FLOAT）与 size=sizeof(float)=4；
 *   - type=TENSOR 但 "t" 键缺省 → 等价空 TensorProto：data_type=0 → DT_UNDEFINED → size=0
 *     （**不是**默认 DT_FLOAT/4）；data_type 超出 ONNX 枚举范围（>13 且 !=16、<0）→ DT_UNDEFINED；
 *   - 同名属性重复出现时后出现者生效（顺序遍历、直接覆盖）；
 *   - name：迁移前 node->name()，迁移后 GetOpName(op_src)（std::string），迁移后必须仍写 name；
 *   - 非法 attribute JSON → FAILED（迁移前无此分支，protobuf 由框架保证；迁移后显式判失败）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - value 张量由真实 ge::Tensor 承载，UT 断言由 data_type 推导出的 dtype 与 size，并对
 *     typed data（float_data / int64_data / int32_data）逐例读回首元素数值（memcpy）；
 *     raw_data 按框架实际形态（protobuf CEscape 转义文本）喂入并校验还原后的首元素数值
 *     （见 ParseRawDataWithEscapedBytes；还原规则见 plugin_util.h 的 UnescapeOnnxString）；
 *   - JSON 张量形态约定：{"name":"value","type":4,"t":{...TensorProto 同名字段...}}
 *     （data_type / raw_data / float_data / int64_data / int32_data / double_data）；
 *     实机以框架实际序列化形态为准；
 *   - 迁移前 node == nullptr → FAILED 的分支在迁移后签名（const ge::Operator&）下不可能触发，
 *     不在覆盖范围；ParseOpToGraphFn 拆图函数不在本次迁移范围，UT 不覆盖。
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "../../../src/framework/constantofshape_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// value 属性的可观测语义：Tensor 的 dtype 与字节数
void ExpectValueTensor(const ge::Operator& op_dest, ge::DataType expect_dtype, size_t expect_size)
{
    ge::Tensor value;
    ASSERT_EQ(op_dest.GetAttr("value", value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value.GetTensorDesc().GetDataType(), expect_dtype);
    EXPECT_EQ(value.GetSize(), expect_size);
}

// 读回 value 张量首元素数值（GE 的 SetAttr/GetAttr 往返保留张量数据）
template <typename T>
void ExpectFirstElementValue(const ge::Operator& op_dest, T expect)
{
    ge::Tensor value;
    ASSERT_EQ(op_dest.GetAttr("value", value), ge::GRAPH_SUCCESS);
    ASSERT_NE(value.GetData(), nullptr);
    ASSERT_GE(value.GetSize(), sizeof(T));
    T actual = T();
    std::memcpy(&actual, value.GetData(), sizeof(T));
    EXPECT_EQ(actual, expect);
}

void ExpectCommonAttrs(const ge::Operator& op_dest)
{
    std::string original_type;
    ASSERT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ConstantOfShape");
    std::string name;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 1); // 固定注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);
}
} // namespace

// 场景1：正常解析——value 为 FP32 标量张量（float_data 承载），dtype=DT_FLOAT、size=4
TEST(OnnxConstantOfShapePluginTest, ParseFloatValueTensor)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"dims":[1],"float_data":[3.5]}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_FLOAT, sizeof(float));
    ExpectFirstElementValue(op_dest, 3.5f); // 张量载荷携带 float_data[0]
    ExpectCommonAttrs(op_dest);
}

// 场景1：raw_data 含需转义字节——框架给出的属性 JSON 按 protobuf CEscape 转义（不可打印字节写成
// \ooo 三位八进制，另有 \\ \" 等两字符转义），插件必须还原成原始字节再当载荷用。本用例的
// raw_data 转义文本 "\\000\\000`@" 还原后 = 00 00 60 40（小端 fp32 的 3.5）——正是实测中
// "TENSOR 属性用 numpy_helper.from_array 编码"会命中的形态：迁移前插件读到原始字节 3.5，
// 若照抄转义文本则会得到 6.41e-10(0x3030305c) 之类的错值。
TEST(OnnxConstantOfShapePluginTest, ParseRawDataWithEscapedBytes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"dims":[1],"raw_data":"\\000\\000`@"}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_FLOAT, sizeof(float));
    ExpectFirstElementValue(op_dest, 3.5f);
}

// 场景1：raw_data 转义文本的字节级还原——覆盖 \ooo 三位八进制（NUL、0x7f 以上高位字节）与
// 可打印 ASCII 原样保留；断言张量首 4 字节与原始字节逐一相同（NUL 不会截断载荷）
TEST(OnnxConstantOfShapePluginTest, ParseRawDataRestoresAllEscapedBytes)
{
    // CEscape 文本 "\200\177\000\001"（JSON 文本里写作 "\\200\\177\\000\\001"）→ 字节 80 7f 00 01
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"dims":[1],"raw_data":"\\200\\177\\000\\001"}}]})");
    ge::Operator op_dest = CreateOperator("coshape");
    ge::Tensor value;

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_FLOAT, sizeof(float));
    ASSERT_EQ(op_dest.GetAttr("value", value), ge::GRAPH_SUCCESS);
    ASSERT_NE(value.GetData(), nullptr);
    const uint8_t expect[4] = {0x80U, 0x7fU, 0x00U, 0x01U};
    EXPECT_EQ(std::memcmp(value.GetData(), expect, sizeof(expect)), 0);
}

// 场景1/4：value 为 FP32 且以 raw_data 承载——dtype/size 仍由 data_type 推导（size 恒为
// GetSizeByDataType(data_type)，与数据载荷形态无关，对照迁移前同款逻辑）
TEST(OnnxConstantOfShapePluginTest, ParseFloatValueTensorWithRawData)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"dims":[1],"raw_data":"AAAA"}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_FLOAT, sizeof(float));
}

// 场景1：正常解析——value 为 INT64 张量，dtype=DT_INT64、size=8
TEST(OnnxConstantOfShapePluginTest, ParseInt64ValueTensor)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":7,"dims":[2],"int64_data":[1,2]}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_INT64, 8);
    ExpectFirstElementValue(op_dest, static_cast<int64_t>(1)); // 张量载荷携带 int64_data[0]
    ExpectCommonAttrs(op_dest);
}

// 场景1：正常解析——value 为 INT32 张量（int32_data 承载），dtype=DT_INT32、size=4
TEST(OnnxConstantOfShapePluginTest, ParseInt32ValueTensor)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":6,"dims":[3],"int32_data":[7,8,9]}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_INT32, 4);
    ExpectFirstElementValue(op_dest, static_cast<int32_t>(7)); // 张量载荷携带 int32_data[0]
}

// 场景4：边界——data_type=16（ONNX BFLOAT_16）→ **dtype 为 DT_BF16**，但值载荷为空：
// 迁移前 ParseTensorValue 的 switch 只处理 INT64/INT32/FLOAT/DOUBLE，其余（含 BFLOAT_16）
// 走 default 分支返回 nullptr → ge::Tensor(desc, nullptr, size) 的 GetSize() 为 0。
// 即 dtype 由 data_type 推出（DT_BF16），字节数由数据指针是否有效决定（此处 0）；
// 该行为迁移前后逐字相同（switch 与张量构造均未变），UT 如实固化。
TEST(OnnxConstantOfShapePluginTest, ParseBfloat16ValueTensor)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":16,"dims":[1]}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_BF16, 0);
}

// 场景2：默认值——无 attribute 键 / 空 attribute 数组：SUCCESS + 默认 value 张量
// （DT_FLOAT / size=sizeof(float)=4），name 与 original_type 仍正常写出
TEST(OnnxConstantOfShapePluginTest, UseDefaultValueWhenAttributeMissing)
{
    {
        ge::Operator op_src = CreateOperator("src"); // 完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("coshape");
        EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
        ExpectValueTensor(op_dest, ge::DT_FLOAT, sizeof(float));
        ExpectCommonAttrs(op_dest);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("coshape");
        EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
        ExpectValueTensor(op_dest, ge::DT_FLOAT, sizeof(float));
    }
}

// 场景4：属性 type 与声明不符按缺失处理——value 误标为 INT(2)，即便带张量载荷也不解析，
// 保留默认 DT_FLOAT/size=4（迁移前的 type 校验即如此）
TEST(OnnxConstantOfShapePluginTest, IgnoreValueWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":2,"i":1,"t":{"data_type":7,"int64_data":[1]}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_FLOAT, sizeof(float));
}

// 场景4：type=TENSOR 但 "t" 键缺省（等价空 TensorProto）：data_type=0 → DT_UNDEFINED、size=0，
// **不回落**默认 DT_FLOAT/4
TEST(OnnxConstantOfShapePluginTest, ParseZeroDataTypeWhenTensorKeyMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":4}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_UNDEFINED, 0);
}

// 场景4：边界——data_type 超出 ONNX 枚举范围（99，且非 BFLOAT_16）→ DT_UNDEFINED、size=0
TEST(OnnxConstantOfShapePluginTest, ParseUnsupportedDataTypeValue)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":99,"dims":[1]}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_UNDEFINED, 0);
}

// 场景1/4：同名属性重复出现——顺序遍历、直接覆盖，后出现者生效（FLOAT 之后 INT64）
TEST(OnnxConstantOfShapePluginTest, LastDuplicateValueWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"float_data":[0.5]}},)"
        R"({"name":"value","type":4,"t":{"data_type":7,"int64_data":[1]}}]})");
    ge::Operator op_dest = CreateOperator("coshape");

    EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::SUCCESS);
    ExpectValueTensor(op_dest, ge::DT_INT64, 8);
    ExpectCommonAttrs(op_dest);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxConstantOfShapePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("coshape");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":4})");
        EXPECT_EQ(domi::ParseParamsConstantOfShape(op_src, op_dest), domi::FAILED);
    }
    // 注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);
}

TEST(OnnxConstantOfShapePluginTest, EmptyFloatPayloadStaysEmpty)
{
    auto source = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":1,"float_data":[]}}]})");
    auto destination = CreateOperator("constant_empty_float");
    ASSERT_EQ(domi::ParseParamsConstantOfShape(source, destination), domi::SUCCESS);
    ExpectValueTensor(destination, ge::DT_FLOAT, 0);
}

TEST(OnnxConstantOfShapePluginTest, UnsupportedTypedUint8PayloadStaysEmpty)
{
    auto source = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":2,"int32_data":[7]}}]})");
    auto destination = CreateOperator("constant_empty_uint8");
    ASSERT_EQ(domi::ParseParamsConstantOfShape(source, destination), domi::SUCCESS);
    ExpectValueTensor(destination, ge::DT_UINT8, 0);
}

TEST(OnnxConstantOfShapePluginTest, ParseEscapedInt64RawData)
{
    auto source = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":4,"t":{"data_type":7,"raw_data":"\\371\\377\\377\\377\\377\\377\\377\\377"}}]})");
    auto destination = CreateOperator("constant_raw_int64");
    ASSERT_EQ(domi::ParseParamsConstantOfShape(source, destination), domi::SUCCESS);
    ExpectValueTensor(destination, ge::DT_INT64, sizeof(int64_t));
    ExpectFirstElementValue(destination, int64_t{-7});
}

TEST(OnnxCommonUtilPluginTest, CheckedNamePreservesSourceName)
{
    std::string name;
    ge::Operator source("None", "TestOp");
    ASSERT_EQ(domi::GetOpNameChecked(source, name), domi::SUCCESS);
    EXPECT_EQ(name, "None");
}

namespace {
struct NameReadFailure {
    ge::graphStatus GetName(ge::AscendString&) const { return ge::GRAPH_FAILED; }
};
} // namespace

TEST(OnnxCommonUtilPluginTest, CheckedNamePropagatesReadFailure)
{
    std::string name = "unchanged";
    EXPECT_EQ(domi::GetOpNameChecked(NameReadFailure{}, name), domi::FAILED);
    EXPECT_EQ(name, "unchanged");
}

TEST(OnnxConstantOfShapePluginTest, PreservesEmptySourceName)
{
    ge::Operator source("", "TestOp");
    auto destination = CreateOperator("constant_empty_name");
    ASSERT_EQ(domi::ParseParamsConstantOfShape(source, destination), domi::SUCCESS);
    std::string name = "unchanged";
    ASSERT_EQ(destination.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(name.empty());
}

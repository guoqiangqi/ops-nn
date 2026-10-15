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
 * 用例说明：NPUGroupQuant onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsNpuGroupQuant(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 属性 dst_type（仅按 name 命中即读，**无 type 校验**）：值必须为 2（int8），
 *     否则立即返回 FAILED（失败时不写任何属性；同名属性重复时前者非法即失败，不读后面的值）；
 *   - i 键缺省按 0（proto3 省略零值）→ 0 != 2 → FAILED；
 *   - 循环结束后恒写出 op_dest 属性 dst_type（ge::DataType 形态），默认 ge::DT_INT8：
 *     属性缺失 / 无 attribute 键时也写出默认值；
 *   - 其它属性名一律忽略；
 *   - 非法 attribute JSON：FAILED，且不写任何属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * quant/group_quant/tests/ut/framework/test_group_quant_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/group_quant_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——dst_type=2 写入属性，类型为 ge::DataType（DT_INT8）
TEST(OnnxNpuGroupQuantPluginTest, ParseDstTypeInt8)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, ge::DT_INT8);
}

// 场景2：无 attribute 键 → SUCCESS，仍写出默认 dst_type=DT_INT8
TEST(OnnxNpuGroupQuantPluginTest, DstTypeDefaultWrittenWhenNoAttribute)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, ge::DT_INT8);
}

// 场景2：attribute 存在但无 dst_type 属性 → 仍写出默认 DT_INT8，其它属性被忽略
TEST(OnnxNpuGroupQuantPluginTest, DstTypeDefaultWrittenWhenDstTypeAbsent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, ge::DT_INT8);
}

// 场景3：失败分支——dst_type=1（非 int8）→ FAILED，且不写任何属性
TEST(OnnxNpuGroupQuantPluginTest, InvalidDstTypeFailsWithoutWriting)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
}

// 场景3/4：dst_type 的 i 键缺省（proto3 零值 → 0）→ 0 != 2 → FAILED
TEST(OnnxNpuGroupQuantPluginTest, DstTypeZeroWhenIKeyOmittedFails)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":2}]})");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
}

// 场景4：边界——无 type 校验：type 误标但带 i=2 仍按值读取；不带 i 则按 0 → FAILED
TEST(OnnxNpuGroupQuantPluginTest, NoTypeCheckReadsIWhenTypeMismatched)
{
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    ge::Operator op_src_mismatch = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":1,"i":2}]})");
    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src_mismatch, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, ge::DT_INT8);

    ge::Operator op_src_f_omitted =
        CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":1,"f":"2"},
             {"name":"dst_type","type":2,"i":2}]})");
    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src_f_omitted, op_dest), domi::FAILED);
}

// 场景4：边界——同名属性重复出现：前者非法立即失败（不读后面的合法值）
TEST(OnnxNpuGroupQuantPluginTest, DuplicateAttrsFailFastOnFirstInvalid)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dst_type","type":2,"i":2},{"name":"dst_type","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
}

// 场景3：负值 dst_type=-1 → FAILED
TEST(OnnxNpuGroupQuantPluginTest, NegativeDstTypeFails)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
}

// 场景3：失败分支——非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxNpuGroupQuantPluginTest, InvalidJsonFails)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_type","type":2,"i":)");
    ge::Operator op_dest = CreateOperator("group_quant");
    ge::DataType dst_type = ge::DT_UNDEFINED;

    EXPECT_EQ(domi::ParseParamsNpuGroupQuant(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
}

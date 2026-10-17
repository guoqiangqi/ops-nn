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

#include "../../../framework/gather_nd_onnx_plugin.cpp"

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
} // namespace

// 场景1：正常解析——batch_dims=0 显式写出后返回 SUCCESS，属性以 int32 形态写出
TEST(OnnxGatherNdPluginTest, ParseBatchDimsZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"batch_dims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("gathernd");

    EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "batch_dims", 0);
}

// 场景2：属性缺失——无 attribute 键 / 空数组 / attribute 非数组，均 SUCCESS 且 batch_dims=0
TEST(OnnxGatherNdPluginTest, UseDefaultZeroWhenAttributeMissing)
{
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("gathernd");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "batch_dims", 0);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("gathernd");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "batch_dims", 0);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        ge::Operator op_dest = CreateOperator("gathernd");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "batch_dims", 0);
    }
}

// 场景3：batch_dims 非 0（仅支持 0）→ FAILED——正数与负数都必须被判失败
TEST(OnnxGatherNdPluginTest, ReturnFailedWhenBatchDimsNonZero)
{
    ge::Operator op_dest = CreateOperator("gathernd");

    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"batch_dims","type":2,"i":1}]})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"batch_dims","type":2,"i":-1}]})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        // 同名属性重复：0 在前、1 在后，后出现者非 0 → FAILED
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":2,"i":0},{"name":"batch_dims","type":2,"i":1}]})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        // 同名属性重复且都为 0 → SUCCESS（顺序遍历、无 break 也不误判）
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":2,"i":0},{"name":"batch_dims","type":2,"i":0}]})");
        ge::Operator op_dest2 = CreateOperator("gathernd2");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest2), domi::SUCCESS);
        ExpectInt32Attr(op_dest2, "batch_dims", 0);
    }
}

// 场景4：proto3 零值缺键——batch_dims 属性存在但 i 键缺省 → 按 0 处理，不失败
TEST(OnnxGatherNdPluginTest, ParseZeroWhenIntKeyOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"batch_dims","type":2}]})");
    ge::Operator op_dest = CreateOperator("gathernd");

    EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "batch_dims", 0);
}

// 场景4：无 type 校验——type 与 INT 不符的属性同样按 name 命中读取：
// (1) type=STRING 但带 i=2：迁移前 attr.i() 取到 2 → FAILED（若误加 type 校验会按缺失跳过、
//     错误地返回 SUCCESS 且 batch_dims=0）；
// (2) type=INTS/FLOAT 且不带 i 键：按 0 处理 → SUCCESS
TEST(OnnxGatherNdPluginTest, ParseAttributesWithoutTypeCheck)
{
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":3,"s":"1","i":2}]})");
        ge::Operator op_dest = CreateOperator("gathernd");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":7,"ints":[1]}]})");
        ge::Operator op_dest = CreateOperator("gathernd");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "batch_dims", 0);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":1,"f":"3.0"}]})");
        ge::Operator op_dest = CreateOperator("gathernd");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "batch_dims", 0);
    }
}

// 场景1/4：无关属性忽略、且不写出额外属性——只有 batch_dims 一个属性被写出（不写 name /
// original_type / dim 等），抓"迁移顺手加写属性/改名"的走样
TEST(OnnxGatherNdPluginTest, OnlyBatchDimsWrittenAndUnknownAttributesIgnored)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"batch_dims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("gathernd");
    std::string name;
    int32_t dim = 0;

    EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "batch_dims", 0);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dim", dim), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON——截断/语法错误，或 i 值非整数（nlohmann 类型异常）→ FAILED
TEST(OnnxGatherNdPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("gathernd");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"batch_dims","type":2,"i":0})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":2,"i":"0"}]})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
}

// 场景3：失败分支不半途写属性——batch_dims 非 0 时在 SetAttr 之前返回 FAILED，
// op_dest 上不得残留 batch_dims（抓"先写后判"的顺序走样）
TEST(OnnxGatherNdPluginTest, DoNotWriteAttrsWhenBatchDimsNonZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"batch_dims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("gathernd");
    int32_t written = 0;

    EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("batch_dims", written), ge::GRAPH_FAILED);
}

// 场景4：int64 边界——迁移前 attr.i() 即 int64，先按 int64 判非 0；超大值（2^32、INT64_MAX、
// 负值 INT64_MIN）都必须判失败，抓"先截断成 int32 再判 0"（2^32 截断为 0）一类走样
TEST(OnnxGatherNdPluginTest, ParseInt64LargeValuesJudgedNonZero)
{
    ge::Operator op_dest = CreateOperator("gathernd");

    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":2,"i":4294967296}]})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":2,"i":9223372036854775807}]})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"batch_dims","type":2,"i":-9223372036854775808}]})");
        EXPECT_EQ(domi::ParseParamsGatherNd(op_src, op_dest), domi::FAILED);
    }
}

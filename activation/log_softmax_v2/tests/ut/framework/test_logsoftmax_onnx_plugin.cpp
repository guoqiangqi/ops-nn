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
 * 用例说明：LogSoftmax（自定义算子 LogSoftmaxV2）onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsLogSoftmax(const ge::Operator&, ge::Operator&)
 * （函数名保持迁移前拼写），并保持迁移前语义：
 *   - 只读一个属性 axis（仅 INT，type=2，迁移前有 attr.type() 校验）；
 *     默认值 -1 来自迁移前函数内局部变量初值 int axis = -1，不是 protobuf 缺省；
 *   - axis 写出的目标属性名是复数 "axes"，类型为 std::vector<int>（单元素列表），
 *     与 ONNX 侧属性名 axis 不同——这正是本用例重点防回归的点；
 *   - axis 缺失 / attribute 数组为空 / 无 attribute 键 / type 不是 INT（如误标为 FLOAT、
 *     INTS）：按缺失处理，保持默认 -1，返回 SUCCESS；
 *   - axis 为负值（如 -1 / -2）：按原值透传，既不做 axis += rank 归一化，也不做合法性校验；
 *   - axis 越界（如 10）：同样原值透传（迁移前不校验范围）；
 *   - axis=0 时 GE 序列化会省略 "i" 键（proto3 零值省略）：按 0 写入，不能落回默认 -1；
 *     多个同名 axis 属性：后读到的覆盖先读到的（迁移前 for 循环逐次赋值）；
 *   - 非法 attribute JSON：返回 FAILED，且不写 axes 属性。
 * 迁移前 "dynamic_cast NodeProto 失败 → FAILED" 的分支随 protobuf 解耦消失（迁移后入参即
 * ge::Operator），UT 不覆盖；本插件不读取任何算子输入（无 GetInputConstData/GetInputDesc），
 * 故输入侧无面外语义。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * activation/log_softmax_v2/tests/ut/framework/test_logsoftmax_onnx_plugin.cpp，
 * 本文件 include 路径即按此位置书写）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../framework/logsoftmax_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis=1 写入 op_dest 属性 axes（列表），且不写单数 axis
TEST(OnnxLogSoftmaxPluginTest, ParseAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9, 9};
    int axis_singular = 9;

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{1}));
    // 迁移前写入名是复数 axes（不是 ONNX 属性名 axis），单数键不应存在
    EXPECT_EQ(op_dest.GetAttr("axis", axis_singular), ge::GRAPH_FAILED);
}

// 场景1：负 axis=-1（ONNX LogSoftmax 的缺省语义值显式出现）——按原值透传
TEST(OnnxLogSoftmaxPluginTest, ParseNegativeAxisMinusOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景1：负 axis=-2——不做 axis += rank 归一化（迁移前直接赋值），原值透传
TEST(OnnxLogSoftmaxPluginTest, ParseNegativeAxisNotNormalized)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-2}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-2}));
}

// 场景4：axis 越界（如 10，超出常规 rank）——迁移前不做范围校验，原值透传
TEST(OnnxLogSoftmaxPluginTest, ParseOutOfRangeAxisPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":10}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{10}));
}

// 场景4：axis=0 但省略 i 键（proto3 零值省略）——按 0 写入，不能落回默认 -1
TEST(OnnxLogSoftmaxPluginTest, ParseZeroAxisWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{0}));
}

// 场景2：axis 缺失（attribute 数组为空）——使用默认值 -1，返回 SUCCESS
TEST(OnnxLogSoftmaxPluginTest, UseDefaultAxisWhenAttributeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景2：无 attribute 键（op_src 未携带属性 JSON）——使用默认值 -1，返回 SUCCESS
TEST(OnnxLogSoftmaxPluginTest, UseDefaultAxisWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景4：axis 的 type 不是 INT（误标为 FLOAT，数据在 f 里）——迁移前 type 校验不通过，
// 按缺失处理取默认 -1，返回 SUCCESS
TEST(OnnxLogSoftmaxPluginTest, IgnoreAxisWithMismatchedTypeFloat)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景4：axis 的 type 不是 INT（误标为 INTS，数据在 ints 里）——同样按缺失处理取默认 -1，
// 不能误读 ints 字段
TEST(OnnxLogSoftmaxPluginTest, IgnoreAxisWithMismatchedTypeInts)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景4：输入侧属性名为 axes（与写出名相同但 ONNX LogSoftmax 并不存在该属性）——
// 只认 axis，不认 axes，取默认 -1
TEST(OnnxLogSoftmaxPluginTest, IgnoreAttributeNamedAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景1：多个同名 axis 属性——迁移前 for 循环逐次赋值，最后一个生效
TEST(OnnxLogSoftmaxPluginTest, ParseLastAxisWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"axis","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{3}));
}

// 场景3：非法 attribute JSON——返回 FAILED，且不写 axes 属性
TEST(OnnxLogSoftmaxPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes;

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

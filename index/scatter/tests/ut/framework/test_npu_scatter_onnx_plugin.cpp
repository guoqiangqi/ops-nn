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
 * 用例说明：NPUScatter onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：index/scatter/framework/npu_scatter_onnx_plugin.cpp（迁移前函数名 ParseParamsNPUScatter，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsNPUScatter(const ge::Operator&, ge::Operator&)）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * index/scatter/tests/ut/framework/test_npu_scatter_onnx_plugin.cpp）。
 *
 * 迁移前语义（逐属性核对，迁移后必须一致）：
 *   - dim（INT，type=2）是**必需属性且只能出现一次**：迁移前用计数器 req_attr_count 统计
 *     "名字与类型均命中"的属性个数，要求 `req_attr_count == REQ_ATTR_NUM(=1)`，
 *     否则 OP_LOGE("Node must have attr dim.") 并返回 FAILED。因此三种情况均失败：
 *     (a) dim 缺失（含 attribute 为空数组 / 无 attribute 键）——计数 0；
 *     (b) dim 的 type 不是 INT（如误标为 FLOAT）——不算命中，计数 0；
 *     (c) dim 出现两次——计数 2（"必须且仅有 1 个"的判据，不是">= 1"）；
 *   - 命中时写出属性 dimension = attr.i()：键名由 onnx 的 dim 改为 dimension（int32）；
 *     i 键缺省（proto3 省略值为 0 的标量）按 0；取值按 `int dim = attr.i();` 的 int64 → int32
 *     收窄赋值；不做范围校验、不做负值归一化（负 dim 原值透传）；
 *     属性名不匹配（如 axis）的无关属性被忽略、不计数；
 *   - 不写 name / original_type，不做 DynamicInputRegister / DynamicOutputRegister；
 *   - 非法 attribute JSON（语法错误，或 i 字段类型非法触发 nlohmann 异常）→ FAILED。
 * 覆盖范围与限制（如实说明）：
 *   - 本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc / GetInputsSize）；
 *   - 迁移前 node == nullptr（dynamic_cast 失败）→ FAILED 的分支在迁移后签名
 *     （const ge::Operator&）下不可能触发，不在覆盖范围；
 *   - 本插件为 NPU 自定义算子（OriginOpType：npu::1::NPUScatter 与 ai.onnx::11~18::NPUScatter，
 *     注册的自定义算子名沿用仓内现状 "ArgMaxGrad"），onnxruntime 无法执行，
 *     数值 golden 由 om/gen_model_npu_scatter.py 的 numpy 参考实现生成（见该脚本 docstring）；
 *   - 本插件无 ParseOpToGraphFn，UT 不涉及拆图。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../framework/npu_scatter_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectDimensionAttr(const ge::Operator& op_dest, int32_t expect)
{
    int32_t dimension = 0;
    ASSERT_EQ(op_dest.GetAttr("dimension", dimension), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dimension, expect);
}
} // namespace

// 场景1：正常解析——dim=1（type=INT）命中，写出 dimension=1（键名由 dim 改为 dimension）
TEST(OnnxNpuScatterPluginTest, ParseDimPositive)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::SUCCESS);
    ExpectDimensionAttr(op_dest, 1);
}

// 场景1：dim 为负值——按原值透传，不做归一化
TEST(OnnxNpuScatterPluginTest, ParseNegativeDimPassThrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::SUCCESS);
    ExpectDimensionAttr(op_dest, -1);
}

// 场景4：dim 属性存在但省略 i 键（proto3 省略值为 0 的标量）——按 0 取值，且计数为 1 → SUCCESS
TEST(OnnxNpuScatterPluginTest, ParseDimZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::SUCCESS);
    ExpectDimensionAttr(op_dest, 0);
}

// 场景3：必需属性 dim 缺失（空 attribute 数组）——计数 0 → FAILED（迁移前"Node must have attr dim."）
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenDimMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3：无 attribute 键（op_src 未携带属性）——同样 FAILED（与迁移前空 NodeProto 一致）
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3/4：dim 的 type 不是 INT（误标为 FLOAT，即便带有 i 键也不算命中）——计数 0 → FAILED
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenDimTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":1,"f":"2.0","i":2}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景4：dim 出现两次——计数 2 ≠ 1 → FAILED（"必须且仅有 1 个"，不是">= 1"）；
// 同时其中混入无关属性（名不匹配）不参与计数
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenDimDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":1},)"
                                               R"({"name":"axis","type":2,"i":3},)"
                                               R"({"name":"dim","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3/4：JSON 语法合法但 i 字段类型非法（i 为字符串，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":"1"}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

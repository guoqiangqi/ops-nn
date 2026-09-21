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

#include "../../../op_graph/ascend_anti_quant_v2_proto.h"
#include "../../../framework/npu_anti_quant_onnx_plugin.cpp"

namespace {
ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src("src", "TestOp");
    if (!attrs.empty()) {
        op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    }
    return op_src;
}
} // namespace

TEST(OnnxAscendAntiQuantV2PluginTest, ParseDstDtype)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_dtype","type":2,"i":27}]})");
    ge::op::AscendAntiQuantV2 op_dest("anti_quant");
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, ge::DT_BF16);
    EXPECT_EQ(op_dest.GetOutputDesc("y").GetDataType(), ge::DT_BF16);
}

TEST(OnnxAscendAntiQuantV2PluginTest, KeepsDefaultWithoutAttributes)
{
    ge::Operator op_src = CreateSourceOperator("");
    ge::op::AscendAntiQuantV2 op_dest("anti_quant");
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, ge::DT_FLOAT16);
    EXPECT_EQ(op_dest.GetOutputDesc("y").GetDataType(), ge::DT_FLOAT16);
}

TEST(OnnxAscendAntiQuantV2PluginTest, ParseZeroDstDtypeWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dst_dtype","type":2}]})");
    ge::op::AscendAntiQuantV2 op_dest("anti_quant");
    int dst_type = -1;

    EXPECT_EQ(domi::ParseParamsAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, ge::DT_FLOAT);
    EXPECT_EQ(op_dest.GetOutputDesc("y").GetDataType(), ge::DT_FLOAT);
}

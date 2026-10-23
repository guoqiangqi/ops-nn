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
#include "ops_nn_onnx_plugin_utils.h"

TEST(OnnxNodeMetadataPluginTest, ReadNodeInputNamesWithoutTensorDescriptors)
{
    ge::Operator source("node", "TestOp");
    source.SetAttr("input", std::vector<ge::AscendString>{"x", "weight", "bias"});
    ASSERT_EQ(source.GetInputsSize(), 0U);
    EXPECT_EQ(domi::GetOnnxInputSize(source), 3U);
}

TEST(OnnxNodeMetadataPluginTest, ReadNodeOutputNamesWithoutTensorDescriptors)
{
    ge::Operator source("node", "TestOp");
    source.SetAttr("output", std::vector<ge::AscendString>{"values", "indices"});
    ASSERT_EQ(source.GetOutputsSize(), 0U);
    EXPECT_EQ(domi::GetOnnxOutputSize(source), 2U);
}

TEST(OnnxNodeMetadataPluginTest, PreserveEmptyOptionalInputSlots)
{
    ge::Operator source("node", "TestOp");
    source.SetAttr("input", std::vector<ge::AscendString>{"x", "", "bias"});
    EXPECT_EQ(domi::GetOnnxInputSize(source), 3U);
}

TEST(OnnxNodeMetadataPluginTest, ExplicitEmptyListsOverrideDescriptors)
{
    ge::Operator source("node", "TestOp");
    source.DynamicInputRegister("x", 2);
    source.DynamicOutputRegister("y", 1);
    source.SetAttr("input", std::vector<ge::AscendString>{});
    source.SetAttr("output", std::vector<ge::AscendString>{});
    EXPECT_EQ(domi::GetOnnxInputSize(source), 0U);
    EXPECT_EQ(domi::GetOnnxOutputSize(source), 0U);
}

TEST(OnnxNodeMetadataPluginTest, FallBackToDescriptorsWhenListsAreAbsent)
{
    ge::Operator source("node", "TestOp");
    source.DynamicInputRegister("x", 2);
    source.DynamicOutputRegister("y", 1);
    EXPECT_EQ(domi::GetOnnxInputSize(source), source.GetInputsSize());
    EXPECT_EQ(domi::GetOnnxOutputSize(source), source.GetOutputsSize());
}

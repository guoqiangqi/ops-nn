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
#include "nn_onnx_plugin_util.h"

TEST(OnnxSourceCountsPluginTest, ReadsOnnxNamesWithoutDescriptors)
{
    ge::Operator source("source", "TestOp");
    source.SetAttr("input", std::vector<ge::AscendString>{"x", "", "weight"});
    source.SetAttr("output", std::vector<ge::AscendString>{"y", "state"});
    ASSERT_EQ(source.GetInputsSize(), 0U);
    ASSERT_EQ(source.GetOutputsSize(), 0U);
    EXPECT_EQ(domi::GetOnnxInputCount(source), 3);
    EXPECT_EQ(domi::GetOnnxOutputCount(source), 2);
}

TEST(OnnxSourceCountsPluginTest, FallsBackOnlyWhenNameAttributesAreAbsent)
{
    ge::Operator source("source", "TestOp");
    source.DynamicInputRegister("x", 4);
    source.DynamicOutputRegister("y", 2);
    EXPECT_EQ(domi::GetOnnxInputCount(source), 4);
    EXPECT_EQ(domi::GetOnnxOutputCount(source), 2);
    source.SetAttr("input", std::vector<ge::AscendString>{});
    source.SetAttr("output", std::vector<ge::AscendString>{});
    EXPECT_EQ(domi::GetOnnxInputCount(source), 0);
    EXPECT_EQ(domi::GetOnnxOutputCount(source), 0);
}

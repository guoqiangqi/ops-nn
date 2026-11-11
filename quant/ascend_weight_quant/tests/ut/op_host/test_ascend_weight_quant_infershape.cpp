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

#include "../../../op_host/ascend_weight_quant_def.cpp"

namespace {
// 对照 canndev 老定义断言 op_def 注册内容（aic-ascend950-ops-info.ini 原条目：
// x/offset int8 HWCN 必选输入，y int8 HWCN 输出，dst_type 可选默认 2/DT_INT8；
// y 仅 int8，与 canndev 实际发布的 ini 条目严格一致）
class AscendWeightQuantDefTest : public testing::Test {
protected:
    ops::AscendWeightQuant def{"AscendWeightQuant"};
    ops::OpAICoreConfig& GetCfg(const char* soc)
    {
        auto& configs = def.AICore().GetAICoreConfigs();
        auto iter = configs.find(ge::AscendString(soc));
        EXPECT_NE(iter, configs.end());
        return iter->second;
    }
};

TEST_F(AscendWeightQuantDefTest, RegistersSocConfigs)
{
    auto& configs = def.AICore().GetAICoreConfigs();
    EXPECT_EQ(configs.size(), 3U);
    EXPECT_NE(configs.find(ge::AscendString("ascend950")), configs.end());
    EXPECT_NE(configs.find(ge::AscendString("ascend960dt")), configs.end());
    EXPECT_NE(configs.find(ge::AscendString("ascend960pr")), configs.end());
}

TEST_F(AscendWeightQuantDefTest, RegistersRequiredInputs)
{
    auto& cfg = GetCfg("ascend950");
    auto& inputs = cfg.GetInputs();
    ASSERT_EQ(inputs.size(), 2U);

    EXPECT_EQ(std::string(inputs[0].GetParamName().GetString()), "x");
    EXPECT_EQ(std::string(inputs[1].GetParamName().GetString()), "offset");
    for (auto& input : inputs) {
        EXPECT_EQ(input.GetParamType(), ops::REQUIRED);
        auto& dtypes = input.GetDataTypes();
        ASSERT_EQ(dtypes.size(), 2U);
        EXPECT_EQ(dtypes[0], ge::DT_INT8);
        EXPECT_EQ(dtypes[1], ge::DT_INT8);
        auto& formats = input.GetFormats();
        ASSERT_EQ(formats.size(), 2U);
        EXPECT_EQ(formats[0], ge::FORMAT_HWCN);
        EXPECT_EQ(formats[1], ge::FORMAT_HWCN);
    }
}

TEST_F(AscendWeightQuantDefTest, RegistersOutputWithDtypeCombinations)
{
    auto& cfg = GetCfg("ascend950");
    auto& outputs = cfg.GetOutputs();
    ASSERT_EQ(outputs.size(), 1U);

    EXPECT_EQ(std::string(outputs[0].GetParamName().GetString()), "y");
    EXPECT_EQ(outputs[0].GetParamType(), ops::REQUIRED);
    auto& dtypes = outputs[0].GetDataTypes();
    ASSERT_EQ(dtypes.size(), 2U);
    EXPECT_EQ(dtypes[0], ge::DT_INT8);
    EXPECT_EQ(dtypes[1], ge::DT_INT8);
    auto& formats = outputs[0].GetFormats();
    ASSERT_EQ(formats.size(), 2U);
    EXPECT_EQ(formats[0], ge::FORMAT_HWCN);
    EXPECT_EQ(formats[1], ge::FORMAT_HWCN);
}

TEST_F(AscendWeightQuantDefTest, RegistersDstTypeAttrWithDefault)
{
    auto& attrs = def.GetAttrs();
    ASSERT_EQ(attrs.size(), 1U);

    EXPECT_EQ(std::string(attrs[0].GetName().GetString()), "dst_type");
    EXPECT_EQ(std::string(attrs[0].GetAttrDefaultVal("").GetString()), "2");
}
} // namespace

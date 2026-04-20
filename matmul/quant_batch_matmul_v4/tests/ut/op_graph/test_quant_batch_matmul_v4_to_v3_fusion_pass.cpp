/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/quant_batch_matmul_v4_to_v3_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

const std::string quantBatchMatmulV4ToV3FusionPassName = "QuantBatchMatmulV4ToV3FusionPass";
const int64_t quantBatchMatmulV4ToV3CaptureTensorIdx = 0l;
class QuantBatchMatmulV4ToV3FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    void SetUp() override
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, quantBatchMatmulV4PatternTest)
{
    ops::QuantBatchMatmulV4ToV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, quantBatchMatmulV4ToV3UnsupportedPlatformFail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ops::QuantBatchMatmulV4ToV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, quantBatchMatmulV4ToV3950PlatformSuccess)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ops::QuantBatchMatmulV4ToV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, quantBatchMatmulV4ToV3950PlatformSuccess)
{
    std::cout<<"======Patterns start======";
    std::vector<PatternUniqPtr> patternGraphs;
    auto graphBuilder = es::EsGraphBuilder(quantBatchMatmulV4ToV3FusionPassName.c_str());

    auto [x1, x2, bias, x1Scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, x2Table] = graphBuilder.CreateInputs<10>();
    int dtype = -1;
    // auto y = es::QuantBatchMatmulV4(x1, x2, bias, x1Scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, x2Table, dtype);
    auto y = es::QuantBatchMatmulV4(x1, x2, nullptr, x1Scale, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr, dtype);

    auto graph = graphBuilder.BuildAndReset({y});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "QuantBatchMatmulV4ToV3FusionPass");
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), 0});

    patternGraphs.emplace_back(std::move(pattern));



    std::cout<<"======Patterns end======";
}
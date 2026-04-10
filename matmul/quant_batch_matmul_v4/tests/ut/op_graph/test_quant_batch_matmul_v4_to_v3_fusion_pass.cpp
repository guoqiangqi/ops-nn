/*
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/quant_batch_matmul_v4_to_v3_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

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
    }
};

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, pattern_test)
{
    ops::QuantBatchMatmulV4ToV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(QuantBatchMatmulV4ToV3FusionPassTest, quant_bmm_v4_x1_int8_x2_int8_out_float16)
{
    std::vector<int64_t> dims_x{-1, -1};
    std::vector<int64_t> dims_scale{-1};
    Shape shape_x(dims_x);
    Shape shape_scale(dims_scale);

    auto graph_builder = es::EsGraphBuilder("quant_bmm_v4_x1_int8_x2_int8_out_float16");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_INT8, FORMAT_ND, shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_INT8, FORMAT_ND, shape_x.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_UINT64, FORMAT_ND, shape_scale.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_UINT64, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_UINT64, FORMAT_ND, shape_scale.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_UINT64, FORMAT_ND, shape_scale.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_UINT64, FORMAT_ND, shape_scale.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_UINT64, FORMAT_ND, shape_scale.GetDims());

    auto qmm_v4 = es::QuantBatchMatmulV4(x1, x2, bias, x1_scale, x2_scale, y_scale,
                                       x1_offset, x2_offset, y_offset, x2_table,
                                       DT_FLOAT16, -1, false, false, -1);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({qmm_v4});
    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4ToV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);

    // For V4 supported types, no fusion should happen
    bool found_v4 = false;
    bool found_v3 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            found_v4 = true;
        }
        if (type == "QuantBatchMatmulV3") {
            found_v3 = true;
        }
    }
    // V4 should remain (no fusion), V3 should not exist
    EXPECT_TRUE(found_v4);
    EXPECT_FALSE(found_v3);
}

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
#include "es_math_ops.h"
#include "../../../op_graph/fusion_pass/quant_batch_matmul_v4_transpose_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

class QuantBatchMatmulV4TransposeFusionPassTest : public testing::Test {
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
};

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern1_ok)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{64, 256};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{64, 1};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern1");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(2, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(3, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    // auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
    //                                           y_scale, x1_offset, x2_offset, y_offset, x2_table,
    //                                           DT_BF16, -1, false, false);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, nullptr, nullptr, transpose_x2_scale,
                                              y_scale, nullptr, nullptr, nullptr, nullptr,
                                              DT_BF16, -1, false, false);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test1");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmmv4_test1");

    bool findQuantBatchMatmulV4 = false;
    bool findTranspose = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        } else if (type == "Transpose") {
            findTranspose = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(node_count, 10);
}

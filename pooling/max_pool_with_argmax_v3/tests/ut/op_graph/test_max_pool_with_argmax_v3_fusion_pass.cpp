/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /*!
 *   (MaxPoolWithArgmax V0/V1/V2 --> MaxPoolWithArgmax V3)
 * case1:
 *         x                            x
 *         |                            |
 *  MaxPoolWithArgmax     ==>  MaxPoolWithArgmaxV3
 *      /     \                      /     \
 *     y    argmax                  y     argmax
 *
 * case2:                                                  
 *         x                            x
 *         |                            |
 *  MaxPoolWithArgmaxV1   ==>  MaxPoolWithArgmaxV3
 *      /     \                      /     \
 *     y    argmax                  y     argmax
 *
 * case3:                                                  
 *         x                            x
 *         |                            |
 *  MaxPoolWithArgmaxV2   ==>  MaxPoolWithArgmaxV3
 *      /     \                      /     \
 *     y    argmax                  y     argmax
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
#include "../../../op_graph/fusion_pass/max_pool_with_argmax_v3_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

class MaxPoolWithArgmaxV3FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_95";
        optiCompilationInfo.soc_version = "Ascend910_95";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    void SetUp() override
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_95";
        optiCompilationInfo.soc_version = "Ascend910_95";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_1)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_1");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());
    auto maxpoolWithArgmaxV1Output = es::MaxPoolWithArgmaxV1(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV1Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test1");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test1");

    bool findV3 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3") {
            findV3 = true;
        }
    }
    EXPECT_EQ(findV3, true);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_2)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_2");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());
    auto maxpoolWithArgmaxV1Output = es::MaxPoolWithArgmaxV1(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV1Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test2");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test2");

    bool findV3 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3") {
            findV3 = true;
        }
    }
    EXPECT_EQ(findV3, true);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_3)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_3");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());
    auto maxpoolWithArgmaxV2Output = es::MaxPoolWithArgmaxV2(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV2Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test3");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test3");

    bool findV3 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3") {
            findV3 = true;
        }
    }
    EXPECT_EQ(findV3, true);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_4)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_4");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, shape_x.GetDims());
    auto maxpoolWithArgmaxV2Output = es::MaxPoolWithArgmaxV2(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV2Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test4");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test4");

    bool findV3 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3") {
            findV3 = true;
        }
    }
    EXPECT_EQ(findV3, true);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_5)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_5");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());
    auto maxpoolWithArgmaxV2Output = es::MaxPoolWithArgmaxV2(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT16);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV2Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test5");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test5");

    bool findV3 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3") {
            findV3 = true;
        }
    }
    EXPECT_EQ(findV3, true);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_6)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_6");
    auto x = graph_builder.CreateInput(0, "x", DT_BF16, FORMAT_NCHW, shape_x.GetDims());
    auto maxpoolWithArgmaxV2Output = es::MaxPoolWithArgmaxV2(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_BF16);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV2Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test6");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test6");

    bool findV3 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3") {
            findV3 = true;
        }
    }
    EXPECT_EQ(findV3, true);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_7)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_7");
    auto x = graph_builder.CreateInput(0, "x", DT_INT32, FORMAT_NCHW, shape_x.GetDims());
    auto maxpoolWithArgmaxV2Output = es::MaxPoolWithArgmaxV2(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_INT32);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV2Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test7");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test7");
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_8)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("maxpoolwithargmaxv3_fusion_pass_test_8");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());
    auto maxpoolWithArgmaxV2Output = es::MaxPoolWithArgmaxV2(x);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({maxpoolWithArgmaxV2Output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpoolwithargmaxv3_test8");
    CustomPassContext pass_context;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpoolwithargmaxv3_test8");
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, maxpoolwithargmaxv3_fusion_pass_test_9)
{
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

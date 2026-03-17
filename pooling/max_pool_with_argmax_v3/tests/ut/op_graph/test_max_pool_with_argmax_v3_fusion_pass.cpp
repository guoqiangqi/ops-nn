/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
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
#include "../../../op_graph/fusion_pass/max_pool_with_argmax_v3_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

class MaxPoolWithArgmaxV3FusionPassTest : public testing::Test {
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

    bool IsMaxPoolWithArgmaxV3InputRight(GNode& node, Shape& shape_x, DataType dtype)
    {
        TensorDesc x_desc;
        node.GetInputDesc(0, x_desc);

        if (x_desc.GetDataType() != dtype) {
            return false;
        }

        if (x_desc.GetShape().GetShapeSize() != shape_x.GetShapeSize()) {
            return false;
        }
        return true;
    }
};

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_93_fp16_OK)
{
    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test1");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test1");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_93_bf16_OK)
{
    std::vector<int64_t> dims_x{2, 32, 16, 16};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_bf16_test");
    auto x = graph_builder.CreateInput(0, "x", DT_BF16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 3, 3};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 1, 1};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "SAME";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test2");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test2");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_BF16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_93_fp32_OK)
{
    std::vector<int64_t> dims_x{1, 128, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_fp32_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test3");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test3");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmaxV1_fusion_93_fp16_OK)
{
    std::vector<int64_t> dims_x{2, 32, 16, 16};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmaxV1_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 3, 3};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 1, 1};
    std::vector<int64_t> dilation{1, 1, 1, 1};

    auto [y, argmax] = es::MaxPoolWithArgmaxV1(x, ksize, strides, pads, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test4");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test4");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmaxV1_fusion_93_bf16_OK)
{
    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmaxV1_fusion_bf16kt_test");
    auto x = graph_builder.CreateInput(0, "x", DT_BF16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};

    auto [y, argmax] = es::MaxPoolWithArgmaxV1(x, ksize, strides, pads, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test5");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test5");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_BF16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmaxV2_fusion_93_fp16_OK)
{
    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmaxV2_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};

    auto [y, argmax] = es::MaxPoolWithArgmaxV2(x, ksize, strides, pads, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test6");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test6");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmaxV2_fusion_950_fp32_OK)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{1, 128, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmaxV2_fusion_950_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};

    auto [y, argmax] = es::MaxPoolWithArgmaxV2(x, ksize, strides, pads, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test7");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test7");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_910B_fp16_OK)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_910B_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test8");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test8");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_nhwc_fp16_OK)
{
    std::vector<int64_t> dims_x{1, 8, 8, 64};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_nhwc_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NHWC, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 2, 2, 1};
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test9");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test9");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmaxV1_fusion_nhwc_bf16_OK)
{
    std::vector<int64_t> dims_x{2, 16, 16, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmaxV1_fusion_nhwc_test");
    auto x = graph_builder.CreateInput(0, "x", DT_BF16, FORMAT_NHWC, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 3, 3, 1};
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{0, 1, 1, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};

    auto [y, argmax] = es::MaxPoolWithArgmaxV1(x, ksize, strides, pads, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test10");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test10");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_BF16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TESTTEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_dtype_int32_Fail)
{
    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_int32_test");
    auto x = graph_builder.CreateInput(0, "x", DT_INT32, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test11");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test11");
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_dtype_int8_Fail)
{
    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_int8_test");
    auto x = graph_builder.CreateInput(0, "x", DT_INT8, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test12");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test12");
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_platform_910A_Fail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910A";
    optiCompilationInfo.soc_version = "Ascend910A";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910A"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_910A_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test13");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test13");
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_platform_910_Fail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910";
    optiCompilationInfo.soc_version = "Ascend910";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_910_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "VALID";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test14");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPasses pass;
    Status status = pass.Run(graph, pass_contex);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test14");
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmaxV1dilation_fp16_OK)
{
    std::vector<int64_t> dims_x{1, 64, 16, 16};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmaxV1_dilation_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 3, 3};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 1, 1};
    std::vector<int64_t> dilation{1, 1, 2, 2};

    auto [y, argmax] = es::MaxPoolWithArgmaxV1(x, ksize, strides, pads, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test15");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test15");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmaxV2_nhwc_fp16_OK)
{
    std::vector<int64_t> dims_x{1, 8, 8, 64};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmaxV2_nhwc_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NHWC, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 2, 2, 1};
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};

    auto [y, argmax] = es::MaxPoolWithArgmaxV2(x, ksize, strides, pads, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test16");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test16");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

TEST_F(MaxPoolWithArgmaxV3FusionPassTest, max_pool_with_argmax_fusion_same_padding_fp16_OK)
{
    std::vector<int64_t> dims_x{1, 64, 8, 8};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("max_pool_with_argmax_fusion_same_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, shape_x.GetDims());

    std::vector<int64_t> ksize{1, 1, 3, 3};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    std::string padding = "SAME";

    auto [y, argmax] = es::MaxPoolWithArgmax(x, ksize, strides, padding, dilation);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y, argmax});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_maxpool_test17");
    CustomPassContext pass_contex;
    ops::MaxPoolWithArgmaxV3FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_maxpool_test17");

    bool findMaxPoolWithArgmaxV3 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "MaxPoolWithArgmaxV3" && IsMaxPoolWithArgmaxV3InputRight(node, shape_x, DT_FLOAT16)) {
            findMaxPoolWithArgmaxV3 = true;
        }
    }
    EXPECT_EQ(findMaxPoolWithArgmaxV3, true);
    EXPECT_EQ(node_count, 2);
}

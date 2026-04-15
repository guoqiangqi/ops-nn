/*
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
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
#include "../../../op_graph/fusion_pass/batch_matmul_to_transpose_batch_matmul_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

class BatchMatMul2TransposeBatchMatMulFusionPassTest : public testing::Test {
protected:
    static void SetPlatform(const std::string &soc)
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = soc;
        optiCompilationInfo.soc_version = soc;
        fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    static std::shared_ptr<Graph> BuildBmmGraph(const std::vector<int64_t> &dims_x1, const std::vector<int64_t> &dims_x2,
                                                const std::vector<int64_t> &dims_y, DataType dtype)
    {
        Shape shape_x1(dims_x1);
        Shape shape_x2(dims_x2);
        Shape shape_y(dims_y);
        auto graph_builder = es::EsGraphBuilder("test");
        auto x1 = graph_builder.CreateInput(0, "x1", dtype, FORMAT_ND, shape_x1.GetDims());
        auto x2 = graph_builder.CreateInput(1, "x2", dtype, FORMAT_ND, shape_x2.GetDims());
        auto bmm = es::BatchMatMulV3(x1, x2);

        TensorDesc x1_desc;
        x1.GetProducer()->GetOutputDesc(0, x1_desc);
        x1_desc.SetDataType(dtype);
        x1_desc.SetShape(shape_x1);
        x1_desc.SetFormat(FORMAT_ND);
        x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

        TensorDesc x2_desc;
        x2.GetProducer()->GetOutputDesc(0, x2_desc);
        x2_desc.SetDataType(dtype);
        x2_desc.SetShape(shape_x2);
        x2_desc.SetFormat(FORMAT_ND);
        x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

        TensorDesc bmm_input_0_desc;
        bmm.GetProducer()->GetInputDesc(0, bmm_input_0_desc);
        bmm_input_0_desc.SetDataType(dtype);
        bmm_input_0_desc.SetShape(shape_x1);
        bmm_input_0_desc.SetFormat(FORMAT_ND);
        bmm.GetProducer()->UpdateInputDesc(0, bmm_input_0_desc);

        TensorDesc bmm_input_1_desc;
        bmm.GetProducer()->GetInputDesc(1, bmm_input_1_desc);
        bmm_input_1_desc.SetDataType(dtype);
        bmm_input_1_desc.SetShape(shape_x2);
        bmm_input_1_desc.SetFormat(FORMAT_ND);
        bmm.GetProducer()->UpdateInputDesc(1, bmm_input_1_desc);

        TensorDesc bmm_output_desc;
        bmm.GetProducer()->GetOutputDesc(0, bmm_output_desc);
        bmm_output_desc.SetDataType(dtype);
        bmm_output_desc.SetShape(shape_y);
        bmm_output_desc.SetFormat(FORMAT_ND);
        bmm.GetProducer()->UpdateOutputDesc(0, bmm_output_desc);
        return graph_builder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{bmm});
    }

    static void SetUpTestCase()
    {
        SetPlatform("Ascend910_93");
    }

    void SetUp() override
    {
        SetPlatform("Ascend910_93");
    }
};

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern_test)
{
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp16_success)
{
    std::vector<int64_t> dims_x1{32, 128, 512};
    std::vector<int64_t> dims_x2{32, 512, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);

    auto graph_builder = es::EsGraphBuilder("test");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape_x2.GetDims());
    auto bmm = es::BatchMatMulV3(x1, x2);

    TensorDesc x1_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_desc);
    x1_desc.SetDataType(DT_FLOAT16);
    x1_desc.SetShape(shape_x1);
    x1_desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

    TensorDesc x2_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_desc);
    x2_desc.SetDataType(DT_FLOAT16);
    x2_desc.SetShape(shape_x2);
    x2_desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

    TensorDesc bmm_input_0_desc;
    bmm.GetProducer()->GetInputDesc(0, bmm_input_0_desc);
    bmm_input_0_desc.SetDataType(DT_FLOAT16);
    bmm_input_0_desc.SetShape(shape_x1);
    bmm_input_0_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(0, bmm_input_0_desc);

    TensorDesc bmm_input_1_desc;
    bmm.GetProducer()->GetInputDesc(1, bmm_input_1_desc);
    bmm_input_1_desc.SetDataType(DT_FLOAT16);
    bmm_input_1_desc.SetShape(shape_x2);
    bmm_input_1_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(1, bmm_input_1_desc);

    std::vector<int64_t> dims_output{32, 128, 128};
    Shape shape_output(dims_output);
    TensorDesc bmm_output_desc;
    bmm.GetProducer()->GetOutputDesc(0, bmm_output_desc);
    bmm_output_desc.SetDataType(DT_FLOAT16);
    bmm_output_desc.SetShape(shape_output);
    bmm_output_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateOutputDesc(0, bmm_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{bmm});
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);

    EXPECT_EQ(status, SUCCESS);

    bool has_tbmm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString node_type;
        node.GetType(node_type);
        if (node_type == "TransposeBatchMatMul") {
            has_tbmm = true;
            break;
        }
    }
    EXPECT_TRUE(has_tbmm);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_success)
{
    std::vector<int64_t> dims_x1{2, 16, 1, 128};
    std::vector<int64_t> dims_x2{1, 16, 128, 64};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);

    auto graph_builder = es::EsGraphBuilder("test");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto bmm = es::BatchMatMulV3(x1, x2);

    TensorDesc x1_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_desc);
    x1_desc.SetDataType(DT_FLOAT);
    x1_desc.SetShape(shape_x1);
    x1_desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

    TensorDesc x2_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_desc);
    x2_desc.SetDataType(DT_FLOAT);
    x2_desc.SetShape(shape_x2);
    x2_desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

    TensorDesc bmm_input_0_desc;
    bmm.GetProducer()->GetInputDesc(0, bmm_input_0_desc);
    bmm_input_0_desc.SetDataType(DT_FLOAT);
    bmm_input_0_desc.SetShape(shape_x1);
    bmm_input_0_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(0, bmm_input_0_desc);

    TensorDesc bmm_input_1_desc;
    bmm.GetProducer()->GetInputDesc(1, bmm_input_1_desc);
    bmm_input_1_desc.SetDataType(DT_FLOAT);
    bmm_input_1_desc.SetShape(shape_x2);
    bmm_input_1_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(1, bmm_input_1_desc);

    std::vector<int64_t> dims_output{2, 16, 1, 64};
    Shape shape_output(dims_output);
    TensorDesc bmm_output_desc;
    bmm.GetProducer()->GetOutputDesc(0, bmm_output_desc);
    bmm_output_desc.SetDataType(DT_FLOAT);
    bmm_output_desc.SetShape(shape_output);
    bmm_output_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateOutputDesc(0, bmm_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{bmm});
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);

    EXPECT_EQ(status, SUCCESS);

    bool has_tbmm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString node_type;
        node.GetType(node_type);
        if (node_type == "TransposeBatchMatMul") {
            has_tbmm = true;
            break;
        }
    }
    EXPECT_TRUE(has_tbmm);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, unsupported_dtype_fail)
{
    std::vector<int64_t> dims_x1{32, 128, 512};
    std::vector<int64_t> dims_x2{32, 512, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);

    auto graph_builder = es::EsGraphBuilder("test");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_INT32, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_INT32, FORMAT_ND, shape_x2.GetDims());
    auto bmm = es::BatchMatMulV3(x1, x2);

    TensorDesc x1_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_desc);
    x1_desc.SetDataType(DT_INT32);
    x1_desc.SetShape(shape_x1);
    x1_desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

    TensorDesc x2_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_desc);
    x2_desc.SetDataType(DT_INT32);
    x2_desc.SetShape(shape_x2);
    x2_desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

    TensorDesc bmm_input_0_desc;
    bmm.GetProducer()->GetInputDesc(0, bmm_input_0_desc);
    bmm_input_0_desc.SetDataType(DT_INT32);
    bmm_input_0_desc.SetShape(shape_x1);
    bmm_input_0_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(0, bmm_input_0_desc);

    TensorDesc bmm_input_1_desc;
    bmm.GetProducer()->GetInputDesc(1, bmm_input_1_desc);
    bmm_input_1_desc.SetDataType(DT_INT32);
    bmm_input_1_desc.SetShape(shape_x2);
    bmm_input_1_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(1, bmm_input_1_desc);

    std::vector<int64_t> dims_output{32, 128, 128};
    Shape shape_output(dims_output);
    TensorDesc bmm_output_desc;
    bmm.GetProducer()->GetOutputDesc(0, bmm_output_desc);
    bmm_output_desc.SetDataType(DT_INT32);
    bmm_output_desc.SetShape(shape_output);
    bmm_output_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateOutputDesc(0, bmm_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{bmm});
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);

    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, unsupported_platform_fail)
{
    SetPlatform("Ascend910A");
    auto graph = BuildBmmGraph({32, 128, 512}, {32, 512, 128}, {32, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_dim_fail)
{
    auto graph = BuildBmmGraph({128, 512}, {512, 128}, {128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_dynamic_shape_fail)
{
    auto graph = BuildBmmGraph({-1, 128, 512}, {-1, 512, 128}, {-1, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp32_kn_not_align_fail)
{
    auto graph = BuildBmmGraph({32, 127, 510}, {32, 510, 129}, {32, 127, 129}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_bf16_success)
{
    auto graph = BuildBmmGraph({32, 128, 512}, {32, 512, 128}, {32, 128, 128}, DT_BF16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_dtype_not_fp32_fail)
{
    auto graph = BuildBmmGraph({2, 16, 1, 128}, {1, 16, 128, 64}, {2, 16, 1, 64}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_shape_mismatch_fail)
{
    auto graph = BuildBmmGraph({2, 16, 1, 128}, {2, 16, 128, 64}, {2, 16, 1, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_inner_axis_too_large_fail)
{
    auto graph = BuildBmmGraph({2, 600, 1, 200}, {1, 600, 200, 64}, {2, 600, 1, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp32_success)
{
    auto graph = BuildBmmGraph({32, 128, 512}, {32, 512, 128}, {32, 128, 128}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp16_success_case2)
{
    auto graph = BuildBmmGraph({64, 256, 512}, {64, 512, 256}, {64, 256, 256}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_success_case2)
{
    auto graph = BuildBmmGraph({4, 8, 1, 64}, {1, 8, 64, 32}, {4, 8, 1, 32}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_success_on_ascend950)
{
    SetPlatform("Ascend950");
    auto graph = BuildBmmGraph({2, 600, 1, 200}, {1, 600, 200, 64}, {2, 600, 1, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp16_success_case3)
{
    auto graph = BuildBmmGraph({16, 128, 1024}, {16, 1024, 256}, {16, 128, 256}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_bf16_success_case2)
{
    auto graph = BuildBmmGraph({8, 256, 512}, {8, 512, 128}, {8, 256, 128}, DT_BF16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_success_case3)
{
    auto graph = BuildBmmGraph({3, 32, 1, 256}, {1, 32, 256, 64}, {3, 32, 1, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_success_on_ascend950_case2)
{
    SetPlatform("Ascend950");
    auto graph = BuildBmmGraph({2, 800, 1, 128}, {1, 800, 128, 64}, {2, 800, 1, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

// ========== 10 success tests ==========

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp16_batch1_success)
{
    auto graph = BuildBmmGraph({1, 128, 512}, {1, 512, 128}, {1, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp32_batch64_k256_n256_success)
{
    auto graph = BuildBmmGraph({64, 128, 256}, {64, 256, 256}, {64, 128, 256}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp16_on_ascend910b_success)
{
    SetPlatform("Ascend910B");
    auto graph = BuildBmmGraph({32, 128, 512}, {32, 512, 128}, {32, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_transpose_x2_success)
{
    auto graph = BuildBmmGraph({2, 16, 1, 128}, {1, 16, 64, 128}, {2, 16, 1, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp16_small_batch_success)
{
    auto graph = BuildBmmGraph({8, 128, 512}, {8, 512, 128}, {8, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp32_k128_n512_success)
{
    auto graph = BuildBmmGraph({16, 256, 128}, {16, 128, 512}, {16, 256, 512}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_large_b2_success)
{
    auto graph = BuildBmmGraph({128, 16, 1, 64}, {1, 16, 64, 32}, {128, 16, 1, 32}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_bf16_batch128_success)
{
    auto graph = BuildBmmGraph({128, 128, 256}, {128, 256, 128}, {128, 128, 128}, DT_BF16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_fp32_inner_axis_100_success)
{
    auto graph = BuildBmmGraph({4, 100, 1, 64}, {1, 100, 64, 32}, {4, 100, 1, 32}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_fp16_batch200_success)
{
    auto graph = BuildBmmGraph({200, 128, 256}, {200, 256, 128}, {200, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

// ========== 10 fail tests ==========

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_batch_too_large_fail)
{
    auto graph = BuildBmmGraph({70000, 128, 512}, {70000, 512, 128}, {70000, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_batch_k_too_large_fail)
{
    auto graph = BuildBmmGraph({512, 128, 512}, {512, 512, 128}, {512, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_k_not_aligned_128_fail)
{
    auto graph = BuildBmmGraph({32, 128, 100}, {32, 100, 128}, {32, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_n_not_aligned_128_fail)
{
    auto graph = BuildBmmGraph({32, 128, 128}, {32, 128, 100}, {32, 128, 100}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_x1_x2_dtype_mismatch_fail)
{
    std::vector<int64_t> dims_x1{32, 128, 512};
    std::vector<int64_t> dims_x2{32, 512, 128};
    std::vector<int64_t> dims_output{32, 128, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_output(dims_output);
    auto graph_builder = es::EsGraphBuilder("test");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto bmm = es::BatchMatMulV3(x1, x2);

    TensorDesc x1_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_desc);
    x1_desc.SetDataType(DT_FLOAT16);
    x1_desc.SetShape(shape_x1);
    x1_desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

    TensorDesc x2_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_desc);
    x2_desc.SetDataType(DT_FLOAT);
    x2_desc.SetShape(shape_x2);
    x2_desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

    TensorDesc bmm_input_0_desc;
    bmm.GetProducer()->GetInputDesc(0, bmm_input_0_desc);
    bmm_input_0_desc.SetDataType(DT_FLOAT16);
    bmm_input_0_desc.SetShape(shape_x1);
    bmm_input_0_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(0, bmm_input_0_desc);

    TensorDesc bmm_input_1_desc;
    bmm.GetProducer()->GetInputDesc(1, bmm_input_1_desc);
    bmm_input_1_desc.SetDataType(DT_FLOAT);
    bmm_input_1_desc.SetShape(shape_x2);
    bmm_input_1_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(1, bmm_input_1_desc);

    TensorDesc bmm_output_desc;
    bmm.GetProducer()->GetOutputDesc(0, bmm_output_desc);
    bmm_output_desc.SetDataType(DT_FLOAT16);
    bmm_output_desc.SetShape(shape_output);
    bmm_output_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateOutputDesc(0, bmm_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{bmm});
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_output_dtype_mismatch_fail)
{
    std::vector<int64_t> dims_x1{32, 128, 512};
    std::vector<int64_t> dims_x2{32, 512, 128};
    std::vector<int64_t> dims_output{32, 128, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_output(dims_output);
    auto graph_builder = es::EsGraphBuilder("test");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape_x2.GetDims());
    auto bmm = es::BatchMatMulV3(x1, x2);

    TensorDesc x1_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_desc);
    x1_desc.SetDataType(DT_FLOAT16);
    x1_desc.SetShape(shape_x1);
    x1_desc.SetFormat(FORMAT_ND);
    x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

    TensorDesc x2_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_desc);
    x2_desc.SetDataType(DT_FLOAT16);
    x2_desc.SetShape(shape_x2);
    x2_desc.SetFormat(FORMAT_ND);
    x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

    TensorDesc bmm_input_0_desc;
    bmm.GetProducer()->GetInputDesc(0, bmm_input_0_desc);
    bmm_input_0_desc.SetDataType(DT_FLOAT16);
    bmm_input_0_desc.SetShape(shape_x1);
    bmm_input_0_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(0, bmm_input_0_desc);

    TensorDesc bmm_input_1_desc;
    bmm.GetProducer()->GetInputDesc(1, bmm_input_1_desc);
    bmm_input_1_desc.SetDataType(DT_FLOAT16);
    bmm_input_1_desc.SetShape(shape_x2);
    bmm_input_1_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateInputDesc(1, bmm_input_1_desc);

    TensorDesc bmm_output_desc;
    bmm.GetProducer()->GetOutputDesc(0, bmm_output_desc);
    bmm_output_desc.SetDataType(DT_FLOAT);
    bmm_output_desc.SetShape(shape_output);
    bmm_output_desc.SetFormat(FORMAT_ND);
    bmm.GetProducer()->UpdateOutputDesc(0, bmm_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{bmm});
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_x1_third_dim_not_1_fail)
{
    auto graph = BuildBmmGraph({2, 16, 2, 128}, {1, 16, 128, 64}, {2, 16, 2, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_x1_x2_b1_mismatch_fail)
{
    auto graph = BuildBmmGraph({2, 16, 1, 128}, {1, 32, 128, 64}, {2, 16, 1, 64}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern2_x1_k_x2_mismatch_fail)
{
    auto graph = BuildBmmGraph({2, 16, 1, 128}, {1, 16, 64, 32}, {2, 16, 1, 32}, DT_FLOAT);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMul2TransposeBatchMatMulFusionPassTest, pattern1_4dim_fail)
{
    auto graph = BuildBmmGraph({32, 16, 128, 512}, {32, 16, 512, 128}, {32, 16, 128, 128}, DT_FLOAT16);
    CustomPassContext pass_context;
    ops::BatchMatMul2TransposeBatchMatMulFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

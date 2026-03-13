/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

    static void InferShapeForTest(
        DataType x1_dtype, DataType x2_dtype, DataType output_dtype,
        Shape& shape_x1, Shape& shape_x2, Shape& shape_scale, Shape& shape_offset,
        es::EsTensorHolder& x1, es::EsTensorHolder& x2, es::EsTensorHolder& x1_scale,
        es::EsTensorHolder& x2_scale, es::EsTensorHolder& x1_offset, es::EsTensorHolder& x2_offset,
        es::EsTensorHolder& transpose, es::EsTensorHolder& quant_bmmv4)
    {
        TensorDesc x1_desc;
        x1.GetProducer()->GetOutputDesc(0, x1_desc);
        x1_desc.SetDataType(x1_dtype);
        x1_desc.SetShape(shape_x1);
        x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

        TensorDesc x2_desc;
        x2.GetProducer()->GetOutputDesc(0, x2_desc);
        x2_desc.SetDataType(x2_dtype);
        x2_desc.SetShape(shape_x2);
        x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

        TensorDesc x1_scale_desc;
        x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_desc);
        x1_scale_desc.SetDataType(DT_FLOAT);
        x1_scale_desc.SetShape(shape_scale);
        x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_desc);

        TensorDesc x2_scale_desc;
        x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_desc);
        x2_scale_desc.SetDataType(DT_FLOAT);
        x2_scale_desc.SetShape(shape_scale);
        x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_desc);

        TensorDesc x1_offset_desc;
        x1_offset.GetProducer()->GetOutputDesc(0, x1_offset_desc);
        x1_offset_desc.SetDataType(DT_FLOAT);
        x1_offset_desc.SetShape(shape_offset);
        x1_offset.GetProducer()->UpdateOutputDesc(0, x1_offset_desc);

        TensorDesc x2_offset_desc;
        x2_offset.GetProducer()->GetOutputDesc(0, x2_offset_desc);
        x2_offset_desc.SetDataType(DT_FLOAT);
        x2_offset_desc.SetShape(shape_offset);
        x2_offset.GetProducer()->UpdateOutputDesc(0, x2_offset_desc);

        TensorDesc transpose_input_desc;
        transpose.GetProducer()->GetInputDesc(0, transpose_input_desc);
        transpose_input_desc.SetDataType(x2_dtype);
        transpose_input_desc.SetShape(shape_x2);
        transpose.GetProducer()->UpdateInputDesc(0, transpose_input_desc);

        TensorDesc transpose_output_desc;
        transpose.GetProducer()->GetOutputDesc(0, transpose_output_desc);
        transpose_output_desc.SetDataType(x2_dtype);
        transpose_output_desc.SetShape(shape_x2);
        transpose.GetProducer()->UpdateOutputDesc(0, transpose_output_desc);

        TensorDesc quant_bmmv4_input_0_desc;
        quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
        quant_bmmv4_input_0_desc.SetDataType(x1_dtype);
        quant_bmmv4_input_0_desc.SetShape(shape_x1);
        quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

        TensorDesc quant_bmmv4_input_1_desc;
        quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
        quant_bmmv4_input_1_desc.SetDataType(x2_dtype);
        quant_bmmv4_input_1_desc.SetShape(shape_x2);
        quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

        TensorDesc quant_bmmv4_output_desc;
        quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
        quant_bmmv4_output_desc.SetDataType(output_dtype);
        quant_bmmv4_output_desc.SetShape(shape_x1);
        quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);
    }

    bool IsQuantBatchMatmulV4InputRight(GNode& node, DataType x1_dtype, DataType x2_dtype, DataType output_dtype,
                                        Shape& shape_x1, Shape& shape_x2)
    {
        TensorDesc x1_desc;
        TensorDesc x2_desc;
        TensorDesc output_desc;

        node.GetInputDesc(0, x1_desc);
        node.GetInputDesc(1, x2_desc);
        node.GetOutputDesc(0, output_desc);

        if (x1_desc.GetDataType() != x1_dtype || x2_desc.GetDataType() != x2_dtype ||
            output_desc.GetDataType() != output_dtype) {
            return false;
        }

        if (x1_desc.GetShape().GetShapeSize() != shape_x1.GetShapeSize() ||
            x2_desc.GetShape().GetShapeSize() != shape_x2.GetShapeSize()) {
            return false;
        }

        return true;
    }
};

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_float4_e2m1_ok)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_test1");
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_test1");

    bool findQuantBatchMatmulV4 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4" && IsQuantBatchMatmulV4InputRight(node, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16, shape_x1, shape_x2)) {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(node_count, 6);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_float_ok)
{
    std::vector<int64_t> dims_x1{512, 512};
    std::vector<int64_t> dims_x2{512, 512};
    std::vector<int64_t> dims_scale{512};
    std::vector<int64_t> dims_offset{512};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_test2");
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_test2");

    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4" && IsQuantBatchMatmulV4InputRight(node, DT_FLOAT8_E4M3FN, DT_FLOAT, DT_BF16, shape_x1, shape_x2)) {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_different_shapes_ok)
{
    std::vector<int64_t> dims_x1{1024, 512};
    std::vector<int64_t> dims_x2{512, 1024};
    std::vector<int64_t> dims_scale{512};
    std::vector<int64_t> dims_offset{512};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);

    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4" && IsQuantBatchMatmulV4InputRight(node, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16, shape_x1, shape_x2)) {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x1_dtype_float16_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT16, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x1_dtype_bf16_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_BF16, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_BF16, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x2_dtype_float16_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT16, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x2_dtype_bf16_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_BF16, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_BF16, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_output_dtype_float16_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_FLOAT16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_output_dtype_float_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_FLOAT,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x1_shape_dim_not_2_fail)
{
    std::vector<int64_t> dims_x1{1, 1024, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x2_shape_dim_not_2_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1, 1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x1_shape_dim_1_fail)
{
    std::vector<int64_t> dims_x1{1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_x2_shape_dim_1_fail)
{
    std::vector<int64_t> dims_x1{1024, 1024};
    std::vector<int64_t> dims_x2{1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_dynamic_shape_fail)
{
    std::vector<int64_t> dims_x1{-1, 1024};
    std::vector<int64_t> dims_x2{1024, 1024};
    std::vector<int64_t> dims_scale{1024};
    std::vector<int64_t> dims_offset{1024};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, test_fusion_min_shape_ok)
{
    std::vector<int64_t> dims_x1{1, 1};
    std::vector<int64_t> dims_x2{1, 1};
    std::vector<int64_t> dims_scale{1};
    std::vector<int64_t> dims_offset{1};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);
    Shape shape_offset(dims_offset);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x1_offset = graph_builder.CreateInput(4, "x1_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());
    auto x2_offset = graph_builder.CreateInput(5, "x2_offset", DT_FLOAT, FORMAT_ND, shape_offset.GetDims());

    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);

    InferShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16,
        shape_x1, shape_x2, shape_scale, shape_offset,
        x1, x2, x1_scale, x2_scale, x1_offset, x2_offset, transpose, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    CustomPassContext pass_contex;
    ge::fusion::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);

    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4" && IsQuantBatchMatmulV4InputRight(node, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_BF16, shape_x1, shape_x2)) {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}
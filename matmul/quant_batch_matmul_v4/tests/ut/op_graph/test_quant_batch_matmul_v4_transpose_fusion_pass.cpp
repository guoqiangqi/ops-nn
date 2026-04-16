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

    static void InferQbmmv4InputShapeForTest(
        DataType x1_dtype, DataType x2_dtype, Shape& x1_shape, Shape& x2_shape, Shape& shape_bias, Shape& x1_scale_shape, Shape& x2_scale_shape, Shape& table_shape,
        es::EsTensorHolder& x1, es::EsTensorHolder& x2, es::EsTensorHolder& bias, es::EsTensorHolder& x1_scale, es::EsTensorHolder& x2_scale, es::EsTensorHolder& y_scale,
        es::EsTensorHolder& x1_offset, es::EsTensorHolder& x2_offset, es::EsTensorHolder& y_offset, es::EsTensorHolder& x2_table)
    {
        TensorDesc x1_output_desc;
        x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
        x1_output_desc.SetDataType(x1_dtype);
        x1_output_desc.SetShape(x1_shape);
        x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);

        TensorDesc x2_output_desc;
        x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
        x2_output_desc.SetDataType(x2_dtype);
        x2_output_desc.SetShape(x2_shape);
        x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);

        TensorDesc bias_output_desc;
        bias.GetProducer()->GetOutputDesc(0, bias_output_desc);
        bias_output_desc.SetDataType(DT_BF16);
        bias_output_desc.SetShape(shape_bias);
        bias.GetProducer()->UpdateOutputDesc(0, bias_output_desc);

        TensorDesc x1_scale_output_desc;
        x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_output_desc);
        x1_scale_output_desc.SetDataType(DT_FLOAT);
        x1_scale_output_desc.SetShape(x1_scale_shape);
        x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_output_desc);

        TensorDesc x2_scale_output_desc;
        x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_output_desc);
        x2_scale_output_desc.SetDataType(DT_FLOAT);
        x2_scale_output_desc.SetShape(x2_scale_shape);
        x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_output_desc);

        TensorDesc y_scale_output_desc;
        y_scale.GetProducer()->GetOutputDesc(0, y_scale_output_desc);
        y_scale_output_desc.SetDataType(DT_FLOAT);
        y_scale_output_desc.SetShape(shape_bias);
        y_scale.GetProducer()->UpdateOutputDesc(0, y_scale_output_desc);

        TensorDesc x1_offset_output_desc;
        x1_offset.GetProducer()->GetOutputDesc(0, x1_offset_output_desc);
        x1_offset_output_desc.SetDataType(DT_FLOAT);
        x1_offset_output_desc.SetShape(x1_scale_shape);
        x1_offset.GetProducer()->UpdateOutputDesc(0, x1_offset_output_desc);

        TensorDesc x2_offset_output_desc;
        x2_offset.GetProducer()->GetOutputDesc(0, x2_offset_output_desc);
        x2_offset_output_desc.SetDataType(DT_FLOAT);
        x2_offset_output_desc.SetShape(x2_scale_shape);
        x2_offset.GetProducer()->UpdateOutputDesc(0, x2_offset_output_desc);

        TensorDesc y_offset_output_desc;
        y_offset.GetProducer()->GetOutputDesc(0, y_offset_output_desc);
        y_offset_output_desc.SetDataType(DT_FLOAT);
        y_offset_output_desc.SetShape(shape_bias);
        y_offset.GetProducer()->UpdateOutputDesc(0, y_offset_output_desc);

        TensorDesc x2_table_output_desc;
        x2_table.GetProducer()->GetOutputDesc(0, x2_table_output_desc);
        x2_table_output_desc.SetDataType(DT_FLOAT);
        x2_table_output_desc.SetShape(table_shape);
        x2_table.GetProducer()->UpdateOutputDesc(0, x2_table_output_desc);
    }

    static void InferTransposeShapeForTest(DataType x_dtype, Shape& x_shape, es::EsTensorHolder& transpose)
    {
        TensorDesc transpose_x_output_desc;
        transpose.GetProducer()->GetOutputDesc(0, transpose_x_output_desc);
        transpose_x_output_desc.SetDataType(x_dtype);
        transpose_x_output_desc.SetShape(x_shape);
        transpose.GetProducer()->UpdateOutputDesc(0, transpose_x_output_desc);

        TensorDesc transpose_x_input_desc;
        transpose.GetProducer()->GetInputDesc(0, transpose_x_input_desc);
        transpose_x_input_desc.SetDataType(x_dtype);
        transpose_x_input_desc.SetShape(x_shape);
        transpose.GetProducer()->UpdateInputDesc(0, transpose_x_input_desc);
    }

    static void InferReshapeShapeForTest(DataType x_dtype, Shape& input_shape, Shape& output_shape, es::EsTensorHolder& reshape)
    {
        TensorDesc reshape_output_desc;
        reshape.GetProducer()->GetOutputDesc(0, reshape_output_desc);
        reshape_output_desc.SetDataType(x_dtype);
        reshape_output_desc.SetShape(output_shape);
        reshape.GetProducer()->UpdateOutputDesc(0, reshape_output_desc);

        TensorDesc reshape_input_desc;
        reshape.GetProducer()->GetInputDesc(0, reshape_input_desc);
        reshape_input_desc.SetDataType(x_dtype);
        reshape_input_desc.SetShape(input_shape);
        reshape.GetProducer()->UpdateInputDesc(0, reshape_input_desc);
    }

    static void InferQbmmv4ShapeForTest(DataType x1_dtype, DataType x2_dtype, Shape& x1_shape, Shape& x2_shape, Shape& y_shape, es::EsTensorHolder& quant_bmmv4, DataType output_dtype = DT_BF16)
    {
        TensorDesc quant_bmmv4_input_0_desc;
        quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
        quant_bmmv4_input_0_desc.SetDataType(x1_dtype);
        quant_bmmv4_input_0_desc.SetShape(x1_shape);
        quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

        TensorDesc quant_bmmv4_input_1_desc;
        quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
        quant_bmmv4_input_1_desc.SetDataType(x2_dtype);
        quant_bmmv4_input_1_desc.SetShape(x2_shape);
        quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

        TensorDesc quant_bmmv4_output_desc;
        quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
        quant_bmmv4_output_desc.SetDataType(output_dtype);
        quant_bmmv4_output_desc.SetShape(y_shape);
        quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);
    }

    bool IsQuantBatchMatmulV4InputRight(GNode& node, const std::vector<int64_t>& x1_shape,
                                        const std::vector<int64_t>& x2_shape, DataType x1_dtype, DataType x2_dtype)
    {
        TensorDesc x1_desc;
        TensorDesc x2_desc;
        node.GetInputDesc(0, x1_desc);
        node.GetInputDesc(1, x2_desc);

        if (x1_desc.GetDataType() != x1_dtype || x2_desc.GetDataType() != x2_dtype) {
            return false;
        }

        if (x1_desc.GetShape().GetDims() != x1_shape || x2_desc.GetShape().GetDims() != x2_shape) {
            return false;
        }
        return true;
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
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
                                              y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                              DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{64, 1};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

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
    EXPECT_EQ(node_count, 12);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_ok)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{256, 64};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{256, 64};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{64, 256};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{64, 256};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test2");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmmv4_test2");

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
    EXPECT_EQ(node_count, 12);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_x1_dtype_fail)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{256, 64};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{256, 64};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_x1_dtype_fail");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{64, 256};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{64, 256};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT16, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT16, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test3");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_x2_dtype_fail)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{256, 64};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{256, 64};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_x2_dtype_fail");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{64, 256};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT16, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{64, 256};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT16, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT16, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test4");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_output_dtype_fail)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{256, 64};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{256, 64};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_output_dtype_fail");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{64, 256};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{64, 256};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4, DT_FLOAT);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test5");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_shape_fail)
{
    std::vector<int64_t> dims_x1{128, 256, 1};
    std::vector<int64_t> dims_x2{256, 64};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{256, 64};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_shape_fail");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{64, 256};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{64, 256};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test6");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_with_reshape_ok)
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_with_reshape");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_reshape");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmmv4_test_pattern2_reshape");

    bool findQuantBatchMatmulV4 = false;
    bool findTranspose = false;
    bool findReshape = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        } else if (type == "Transpose") {
            findTranspose = true;
        } else if (type == "Reshape") {
            findReshape = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findReshape, false);
    EXPECT_EQ(node_count, 12);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_scale_1_n_ok)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{64, 256};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{1, 64};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_scale_1_n");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_scale_1_n");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findQuantBatchMatmulV4 = false;
    bool findTranspose = false;
    bool findReshape = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        } else if (type == "Transpose") {
            findTranspose = true;
        } else if (type == "Reshape") {
            findReshape = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findReshape, false);
    EXPECT_EQ(node_count, 12);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_large_dims_ok)
{
    std::vector<int64_t> dims_x1{2048, 4096};
    std::vector<int64_t> dims_x2{128, 4096};
    std::vector<int64_t> dims_bias{128};
    std::vector<int64_t> dims_x1_scale{2048};
    std::vector<int64_t> dims_x2_scale{128, 1};
    std::vector<int64_t> dims_table{4096, 16};
    std::vector<int64_t> dims_y{2048, 128};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_large_dims");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{4096, 128};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{128};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_large_dims");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_invalid_reshape_shape_fail)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{64, 256};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{64, 256};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_invalid_reshape");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64 * 256};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_invalid_reshape");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_x2_scale_3d_fail)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{64, 256};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_x2_scale{1, 64, 1};
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_x2_scale_3d");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_x2_scale_3d");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_x1_dtype_fail)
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_x1_dtype");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT16, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT16, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_x1_dtype");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_x2_dtype_fail)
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_x2_dtype");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT16, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT16, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT16, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_x2_dtype");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_output_dtype_fail)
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_output_dtype");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_FLOAT, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4, DT_FLOAT);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_output_dtype");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern2_x1_3d_fail)
{
    std::vector<int64_t> dims_x1{128, 256, 1};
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern2_x1_3d");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern2_x1_3d");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// Test for Pattern3: Dynamic shape scenario with reshape equivalent to transpose
// In dynamic shape, x2_scale may have shape (?, n) where ? is unknown/dynamic
// The reshape is equivalent to transpose for fusion
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_dynamic_shape_ok)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{64, 256};
    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    // x2_scale has 2D shape where first dimension can be 1 (equivalent to transpose)
    // For dynamic shape with actual unknown dimension, the pattern matching will
    // work through the reshape node (which represents the pack->gather->shape chain)
    std::vector<int64_t> dims_x2_scale{1, 64};  // first dimension is 1, equivalent to transpose
    std::vector<int64_t> dims_table{256, 16};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape x2_scale_shape(dims_x2_scale);
    Shape table_shape(dims_table);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_dynamic");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    // For dynamic shape scenario, reshape with -1 dimension
    // This represents: data -> shape -> gather -> pack -> reshape chain
    // where reshape input has 2D shape with one dimension being 1
    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    // Reshape output dimension is dynamic (-1)
    std::vector<int64_t> dims_reshape_x2_scale{64};
    Shape x2_reshape_shape_scale(dims_reshape_x2_scale);
    InferReshapeShapeForTest(DT_FLOAT, x2_scale_shape, x2_reshape_shape_scale, reshape_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_dynamic");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmmv4_test_pattern3_dynamic");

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
    EXPECT_EQ(node_count, 12);
}

// Test fusion with optional inputs not provided (bias, x1_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table).
// After building the graph, remove the data edges for optional inputs so that the node truly lacks them.
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_optional_inputs_not_provided)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{64, 256};
    std::vector<int64_t> dims_x2_scale{64, 1};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape x2_scale_shape(dims_x2_scale);
    Shape y_shape(dims_y);

    std::vector<int64_t> dims_bias{64};
    std::vector<int64_t> dims_x1_scale{128};
    std::vector<int64_t> dims_y_scale{64};
    std::vector<int64_t> dims_x1_offset{128};
    std::vector<int64_t> dims_x2_offset{1};
    std::vector<int64_t> dims_y_offset{64};
    std::vector<int64_t> dims_table{256, 16};
    Shape shape_bias(dims_bias);
    Shape x1_scale_shape(dims_x1_scale);
    Shape y_scale_shape(dims_y_scale);
    Shape x1_offset_shape(dims_x1_offset);
    Shape x2_offset_shape(dims_x2_offset);
    Shape y_offset_shape(dims_y_offset);
    Shape table_shape(dims_table);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_optional_not_provided");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1_scale_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, y_scale_shape.GetDims());
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset", DT_FLOAT, FORMAT_ND, x1_offset_shape.GetDims());
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset", DT_FLOAT, FORMAT_ND, x2_offset_shape.GetDims());
    auto y_offset = graph_builder.CreateInput(8, "y_offset", DT_FLOAT, FORMAT_ND, y_offset_shape.GetDims());
    auto x2_table = graph_builder.CreateInput(9, "x2_table", DT_FLOAT, FORMAT_ND, table_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
                                               y_scale, x1_offset, x2_offset, y_offset, x2_table,
                                               DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{1, 64};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    InferQbmmv4InputShapeForTest(
        DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_shape, shape_bias, x1_scale_shape, x2_scale_shape, table_shape,
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table);

    InferQbmmv4ShapeForTest(DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, x1_shape, x2_transpose_shape, y_shape, quant_bmmv4);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(outputs);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_optional_not_provided");

    // Remove data edges for optional inputs: bias(2), x1_scale(3), y_scale(5), x1_offset(6), x2_offset(7), y_offset(8), x2_table(9)
    GNode quant_bmmv4_node;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            quant_bmmv4_node = node;
            break;
        }
    }
    AscendString node_type;
    ASSERT_TRUE(quant_bmmv4_node.GetType(node_type) == GRAPH_SUCCESS);
    std::vector<int> optional_input_indices = {2, 3, 5, 6, 7, 8, 9};
    for (int idx : optional_input_indices) {
        auto in_nodes = quant_bmmv4_node.GetInDataNodesAndPortIndexs(idx);
        if (in_nodes.first != nullptr) {
            graph->RemoveEdge(*in_nodes.first, in_nodes.second, quant_bmmv4_node, idx);
        }
    }

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmmv4_test_optional_not_provided");

    bool findQuantBatchMatmulV4 = false;
    bool findTranspose = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
            bool transpose_x2 = false;
            node.GetAttr("transpose_x2", transpose_x2);
            EXPECT_EQ(transpose_x2, true);
        } else if (type == "Transpose") {
            findTranspose = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findTranspose, false);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern5_simplified_ok)
{
    std::vector<int64_t> dims_x1{128, 256};
    std::vector<int64_t> dims_x2{64, 256};
    std::vector<int64_t> dims_x2_scale{64, 1};
    std::vector<int64_t> dims_y_scale{64};
    std::vector<int64_t> dims_y{128, 64};
    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape x2_scale_shape(dims_x2_scale);
    Shape y_scale_shape(dims_y_scale);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern5_simplified");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(2, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(3, "y_scale", DT_UINT64, FORMAT_ND, y_scale_shape.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, nullptr, nullptr, transpose_x2_scale, y_scale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1, false, false);

    std::vector<int64_t> dims_transpose_x2{256, 64};
    Shape x2_transpose_shape(dims_transpose_x2);
    InferTransposeShapeForTest(DT_FLOAT4_E2M1, x2_transpose_shape, transpose_x2);

    std::vector<int64_t> dims_transpose_x2_scale{1, 64};
    Shape x2_transpose_shape_scale(dims_transpose_x2_scale);
    InferTransposeShapeForTest(DT_FLOAT, x2_transpose_shape_scale, transpose_x2_scale);

    TensorDesc x1_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_desc);
    x1_desc.SetDataType(DT_FLOAT8_E4M3FN);
    x1_desc.SetShape(x1_shape);
    x1.GetProducer()->UpdateOutputDesc(0, x1_desc);

    TensorDesc x2_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_desc);
    x2_desc.SetDataType(DT_FLOAT4_E2M1);
    x2_desc.SetShape(x2_shape);
    x2.GetProducer()->UpdateOutputDesc(0, x2_desc);

    TensorDesc x2_scale_desc;
    x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_desc);
    x2_scale_desc.SetDataType(DT_FLOAT);
    x2_scale_desc.SetShape(x2_scale_shape);
    x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_desc);

    TensorDesc y_scale_desc;
    y_scale.GetProducer()->GetOutputDesc(0, y_scale_desc);
    y_scale_desc.SetDataType(DT_UINT64);
    y_scale_desc.SetShape(y_scale_shape);
    y_scale.GetProducer()->UpdateOutputDesc(0, y_scale_desc);

    TensorDesc quant_bmmv4_input_0_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
    quant_bmmv4_input_0_desc.SetDataType(DT_FLOAT8_E4M3FN);
    quant_bmmv4_input_0_desc.SetShape(x1_shape);
    quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

    TensorDesc quant_bmmv4_input_1_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
    quant_bmmv4_input_1_desc.SetDataType(DT_FLOAT4_E2M1);
    quant_bmmv4_input_1_desc.SetShape(x2_transpose_shape);
    quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

    TensorDesc quant_bmmv4_output_desc;
    quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
    quant_bmmv4_output_desc.SetDataType(DT_BF16);
    quant_bmmv4_output_desc.SetShape(y_shape);
    quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern5_simplified");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmmv4_test_pattern5_simplified");

    bool findQuantBatchMatmulV4 = false;
    bool findTranspose = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
            bool transpose_x2 = false;
            node.GetAttr("transpose_x2", transpose_x2);
            EXPECT_EQ(transpose_x2, true);
        } else if (type == "Transpose") {
            findTranspose = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findTranspose, false);
}

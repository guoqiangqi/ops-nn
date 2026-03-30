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

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_n1_shape_ok)
{
    // Pattern3: (n, 1) shape with Shape-Gather-Pack-Reshape structure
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_n1");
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

    // Shape-Gather-Pack-Reshape structure for (n, 1) -> extract dim 0
    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({0}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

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
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_n1");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmmv4_test_pattern3_n1");

    bool findQuantBatchMatmulV4 = false;
    bool findTranspose = false;
    bool findShape = false;
    bool findGather = false;
    bool findPack = false;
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
        } else if (type == "Shape") {
            findShape = true;
        } else if (type == "Gather") {
            findGather = true;
        } else if (type == "Pack") {
            findPack = true;
        } else if (type == "Reshape") {
            findReshape = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findShape, false);
    EXPECT_EQ(findGather, false);
    EXPECT_EQ(findPack, false);
    EXPECT_EQ(findReshape, false);
    EXPECT_EQ(node_count, 12);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_1n_shape_ok)
{
    // Pattern3: (1, n) shape with Shape-Gather-Pack-Reshape structure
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_1n");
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

    // Shape-Gather-Pack-Reshape structure for (1, n) -> extract dim 1
    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({1}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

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
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_1n");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findQuantBatchMatmulV4 = false;
    bool findTranspose = false;
    bool findShape = false;
    bool findGather = false;
    bool findPack = false;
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
        } else if (type == "Shape") {
            findShape = true;
        } else if (type == "Gather") {
            findGather = true;
        } else if (type == "Pack") {
            findPack = true;
        } else if (type == "Reshape") {
            findReshape = true;
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findShape, false);
    EXPECT_EQ(findGather, false);
    EXPECT_EQ(findPack, false);
    EXPECT_EQ(findReshape, false);
    EXPECT_EQ(node_count, 12);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_x1_dtype_fail)
{
    // Pattern3: x1 dtype failure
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_x1_dtype");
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

    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({0}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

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
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_x1_dtype");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_x2_dtype_fail)
{
    // Pattern3: x2 dtype failure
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_x2_dtype");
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

    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({0}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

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
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_x2_dtype");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_output_dtype_fail)
{
    // Pattern3: output dtype failure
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_output_dtype");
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

    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({0}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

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
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_output_dtype");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_x1_3d_fail)
{
    // Pattern3: x1 3D shape failure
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_x1_3d");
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

    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({0}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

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
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_x1_3d");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_batch_matmul_v4_transpose_fusion_pattern3_large_dims_ok)
{
    // Pattern3: large dimensions test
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

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern3_large_dims");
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

    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({0}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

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
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test_pattern3_large_dims");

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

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

    bool IsQuantBatchMatmulV4InputRight(GNode& node, DataType x1_dtype, DataType x2_dtype, DataType output_dtype)
    {
        TensorDesc x1_desc;
        TensorDesc x2_desc;
        TensorDesc output_desc;

        node.GetInputDesc(0, x1_desc);
        node.GetInputDesc(1, x2_desc);
        node.GetOutputDesc(0, output_desc);

        if (x1_desc.GetDataType() != x1_dtype || x2_desc.GetDataType() != x2_dtype) {
            return false;
        }

        if (output_desc.GetDataType() != output_dtype) {
            return false;
        }
        return true;
    }

    bool CheckTransposeAttr(GNode& node, bool expected_transpose)
    {
        bool transpose_x2 = false;
        node.GetAttr("transpose_x2", transpose_x2);
        return transpose_x2 == expected_transpose;
    }
};

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, pattern1_basic_transpose_fusion_OK)
{
    std::vector<int64_t> dims_x1{1, 128};
    std::vector<int64_t> dims_x2{128, 256};
    std::vector<int64_t> dims_scale{1, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern1");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, x2, nullptr, x1_scale, x2_scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1, false, true);

    TensorDesc x1_output_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
    x1_output_desc.SetDataType(DT_FLOAT8_E4M3FN);
    x1_output_desc.SetShape(shape_x1);
    x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);

    TensorDesc x2_output_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
    x2_output_desc.SetDataType(DT_FLOAT);
    x2_output_desc.SetShape(shape_x2);
    x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);

    TensorDesc x1_scale_output_desc;
    x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_output_desc);
    x1_scale_output_desc.SetDataType(DT_FLOAT);
    x1_scale_output_desc.SetShape(shape_scale);
    x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_output_desc);

    TensorDesc x2_scale_output_desc;
    x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_output_desc);
    x2_scale_output_desc.SetDataType(DT_FLOAT);
    x2_scale_output_desc.SetShape(shape_scale);
    x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_output_desc);

    TensorDesc quant_bmmv4_input_0_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
    quant_bmmv4_input_0_desc.SetDataType(DT_FLOAT8_E4M3FN);
    quant_bmmv4_input_0_desc.SetShape(shape_x1);
    quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

    TensorDesc quant_bmmv4_input_1_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
    quant_bmmv4_input_1_desc.SetDataType(DT_FLOAT);
    quant_bmmv4_input_1_desc.SetShape(shape_x2);
    quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

    std::vector<int64_t> output_dims{1, 256};
    Shape output_shape(output_dims);
    TensorDesc quant_bmmv4_output_desc;
    quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
    quant_bmmv4_output_desc.SetDataType(DT_BF16);
    quant_bmmv4_output_desc.SetShape(output_shape);
    quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(outputs);
    CustomPassContext pass_contex;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);

    bool find_quant_bmmv4 = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            if (IsQuantBatchMatmulV4InputRight(node, DT_FLOAT8_E4M3FN, DT_FLOAT, DT_BF16)) {
                if (CheckTransposeAttr(node, false)) {
                    find_quant_bmmv4 = true;
                }
            }
        }
    }
    EXPECT_EQ(find_quant_bmmv4, true);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, x1_dtype_not_support_fusion_Fail)
{
    std::vector<int64_t> dims_x1{1, 128};
    std::vector<int64_t> dims_x2{128, 256};
    std::vector<int64_t> dims_scale{1, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_x1_dtype_error");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, x2, nullptr, x1_scale, x2_scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1, false, true);

    TensorDesc x1_output_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
    x1_output_desc.SetDataType(DT_FLOAT16);
    x1_output_desc.SetShape(shape_x1);
    x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);

    TensorDesc x2_output_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
    x2_output_desc.SetDataType(DT_FLOAT);
    x2_output_desc.SetShape(shape_x2);
    x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);

    TensorDesc x1_scale_output_desc;
    x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_output_desc);
    x1_scale_output_desc.SetDataType(DT_FLOAT);
    x1_scale_output_desc.SetShape(shape_scale);
    x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_output_desc);

    TensorDesc x2_scale_output_desc;
    x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_output_desc);
    x2_scale_output_desc.SetDataType(DT_FLOAT);
    x2_scale_output_desc.SetShape(shape_scale);
    x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_output_desc);

    TensorDesc quant_bmmv4_input_0_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
    quant_bmmv4_input_0_desc.SetDataType(DT_FLOAT16);
    quant_bmmv4_input_0_desc.SetShape(shape_x1);
    quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

    TensorDesc quant_bmmv4_input_1_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
    quant_bmmv4_input_1_desc.SetDataType(DT_FLOAT);
    quant_bmmv4_input_1_desc.SetShape(shape_x2);
    quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

    std::vector<int64_t> output_dims{1, 256};
    Shape output_shape(output_dims);
    TensorDesc quant_bmmv4_output_desc;
    quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
    quant_bmmv4_output_desc.SetDataType(DT_BF16);
    quant_bmmv4_output_desc.SetShape(output_shape);
    quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(outputs);
    CustomPassContext pass_contex;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, x2_dtype_not_support_fusion_Fail)
{
    std::vector<int64_t> dims_x1{1, 128};
    std::vector<int64_t> dims_x2{128, 256};
    std::vector<int64_t> dims_scale{1, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_x2_dtype_error");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, x2, nullptr, x1_scale, x2_scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1, false, true);

    TensorDesc x1_output_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
    x1_output_desc.SetDataType(DT_FLOAT8_E4M3FN);
    x1_output_desc.SetShape(shape_x1);
    x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);

    TensorDesc x2_output_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
    x2_output_desc.SetDataType(DT_FLOAT16);
    x2_output_desc.SetShape(shape_x2);
    x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);

    TensorDesc x1_scale_output_desc;
    x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_output_desc);
    x1_scale_output_desc.SetDataType(DT_FLOAT);
    x1_scale_output_desc.SetShape(shape_scale);
    x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_output_desc);

    TensorDesc x2_scale_output_desc;
    x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_output_desc);
    x2_scale_output_desc.SetDataType(DT_FLOAT);
    x2_scale_output_desc.SetShape(shape_scale);
    x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_output_desc);

    TensorDesc quant_bmmv4_input_0_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
    quant_bmmv4_input_0_desc.SetDataType(DT_FLOAT8_E4M3FN);
    quant_bmmv4_input_0_desc.SetShape(shape_x1);
    quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

    TensorDesc quant_bmmv4_input_1_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
    quant_bmmv4_input_1_desc.SetDataType(DT_FLOAT16);
    quant_bmmv4_input_1_desc.SetShape(shape_x2);
    quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

    std::vector<int64_t> output_dims{1, 256};
    Shape output_shape(output_dims);
    TensorDesc quant_bmmv4_output_desc;
    quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
    quant_bmmv4_output_desc.SetDataType(DT_BF16);
    quant_bmmv4_output_desc.SetShape(output_shape);
    quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(outputs);
    CustomPassContext pass_contex;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, output_dtype_not_support_fusion_Fail)
{
    std::vector<int64_t> dims_x1{1, 128};
    std::vector<int64_t> dims_x2{128, 256};
    std::vector<int64_t> dims_scale{1, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_output_dtype_error");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, x2, nullptr, x1_scale, x2_scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_FLOAT16, -1, false, true);

    TensorDesc x1_output_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
    x1_output_desc.SetDataType(DT_FLOAT8_E4M3FN);
    x1_output_desc.SetShape(shape_x1);
    x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);

    TensorDesc x2_output_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
    x2_output_desc.SetDataType(DT_FLOAT);
    x2_output_desc.SetShape(shape_x2);
    x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);

    TensorDesc x1_scale_output_desc;
    x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_output_desc);
    x1_scale_output_desc.SetDataType(DT_FLOAT);
    x1_scale_output_desc.SetShape(shape_scale);
    x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_output_desc);

    TensorDesc x2_scale_output_desc;
    x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_output_desc);
    x2_scale_output_desc.SetDataType(DT_FLOAT);
    x2_scale_output_desc.SetShape(shape_scale);
    x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_output_desc);

    TensorDesc quant_bmmv4_input_0_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
    quant_bmmv4_input_0_desc.SetDataType(DT_FLOAT8_E4M3FN);
    quant_bmmv4_input_0_desc.SetShape(shape_x1);
    quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

    TensorDesc quant_bmmv4_input_1_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
    quant_bmmv4_input_1_desc.SetDataType(DT_FLOAT);
    quant_bmmv4_input_1_desc.SetShape(shape_x2);
    quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

    std::vector<int64_t> output_dims{1, 256};
    Shape output_shape(output_dims);
    TensorDesc quant_bmmv4_output_desc;
    quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
    quant_bmmv4_output_desc.SetDataType(DT_FLOAT16);
    quant_bmmv4_output_desc.SetShape(output_shape);
    quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(outputs);
    CustomPassContext pass_contex;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, input_shape_not_2d_fusion_Fail)
{
    std::vector<int64_t> dims_x1{1, 128, 64};
    std::vector<int64_t> dims_x2{128, 256};
    std::vector<int64_t> dims_scale{1, 128, 64};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_shape_error");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, x2, nullptr, x1_scale, x2_scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1, false, true);

    TensorDesc x1_output_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
    x1_output_desc.SetDataType(DT_FLOAT8_E4M3FN);
    x1_output_desc.SetShape(shape_x1);
    x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);

    TensorDesc x2_output_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
    x2_output_desc.SetDataType(DT_FLOAT);
    x2_output_desc.SetShape(shape_x2);
    x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);

    TensorDesc x1_scale_output_desc;
    x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_output_desc);
    x1_scale_output_desc.SetDataType(DT_FLOAT);
    x1_scale_output_desc.SetShape(shape_scale);
    x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_output_desc);

    TensorDesc x2_scale_output_desc;
    x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_output_desc);
    x2_scale_output_desc.SetDataType(DT_FLOAT);
    x2_scale_output_desc.SetShape(shape_scale);
    x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_output_desc);

    TensorDesc quant_bmmv4_input_0_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
    quant_bmmv4_input_0_desc.SetDataType(DT_FLOAT8_E4M3FN);
    quant_bmmv4_input_0_desc.SetShape(shape_x1);
    quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

    TensorDesc quant_bmmv4_input_1_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
    quant_bmmv4_input_1_desc.SetDataType(DT_FLOAT);
    quant_bmmv4_input_1_desc.SetShape(shape_x2);
    quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

    TensorDesc quant_bmmv4_output_desc;
    quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
    quant_bmmv4_output_desc.SetDataType(DT_BF16);
    quant_bmmv4_output_desc.SetShape(shape_x1);
    quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(outputs);
    CustomPassContext pass_contex;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, transpose_x2_false_not_fusion_Fail)
{
    std::vector<int64_t> dims_x1{1, 128};
    std::vector<int64_t> dims_x2{128, 256};
    std::vector<int64_t> dims_scale{1, 128};
    Shape shape_x1(dims_x1);
    Shape shape_x2(dims_x2);
    Shape shape_scale(dims_scale);

    auto graph_builder = es::EsGraphBuilder("quant_batch_matmul_v4_no_transpose_fusion");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, shape_x1.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape_x2.GetDims());
    auto x1_scale = graph_builder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());
    auto x2_scale = graph_builder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, shape_scale.GetDims());

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, x2, nullptr, x1_scale, x2_scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1, false, false);

    TensorDesc x1_output_desc;
    x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
    x1_output_desc.SetDataType(DT_FLOAT8_E4M3FN);
    x1_output_desc.SetShape(shape_x1);
    x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);

    TensorDesc x2_output_desc;
    x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
    x2_output_desc.SetDataType(DT_FLOAT);
    x2_output_desc.SetShape(shape_x2);
    x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);

    TensorDesc x1_scale_output_desc;
    x1_scale.GetProducer()->GetOutputDesc(0, x1_scale_output_desc);
    x1_scale_output_desc.SetDataType(DT_FLOAT);
    x1_scale_output_desc.SetShape(shape_scale);
    x1_scale.GetProducer()->UpdateOutputDesc(0, x1_scale_output_desc);

    TensorDesc x2_scale_output_desc;
    x2_scale.GetProducer()->GetOutputDesc(0, x2_scale_output_desc);
    x2_scale_output_desc.SetDataType(DT_FLOAT);
    x2_scale_output_desc.SetShape(shape_scale);
    x2_scale.GetProducer()->UpdateOutputDesc(0, x2_scale_output_desc);

    TensorDesc quant_bmmv4_input_0_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(0, quant_bmmv4_input_0_desc);
    quant_bmmv4_input_0_desc.SetDataType(DT_FLOAT8_E4M3FN);
    quant_bmmv4_input_0_desc.SetShape(shape_x1);
    quant_bmmv4.GetProducer()->UpdateInputDesc(0, quant_bmmv4_input_0_desc);

    TensorDesc quant_bmmv4_input_1_desc;
    quant_bmmv4.GetProducer()->GetInputDesc(1, quant_bmmv4_input_1_desc);
    quant_bmmv4_input_1_desc.SetDataType(DT_FLOAT);
    quant_bmmv4_input_1_desc.SetShape(shape_x2);
    quant_bmmv4.GetProducer()->UpdateInputDesc(1, quant_bmmv4_input_1_desc);

    std::vector<int64_t> output_dims{1, 256};
    Shape output_shape(output_dims);
    TensorDesc quant_bmmv4_output_desc;
    quant_bmmv4.GetProducer()->GetOutputDesc(0, quant_bmmv4_output_desc);
    quant_bmmv4_output_desc.SetDataType(DT_BF16);
    quant_bmmv4_output_desc.SetShape(output_shape);
    quant_bmmv4.GetProducer()->UpdateOutputDesc(0, quant_bmmv4_output_desc);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset(outputs);
    CustomPassContext pass_contex;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

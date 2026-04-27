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
#include "ge/ge_utils.h"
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

    auto graphBuilder = es::EsGraphBuilder("quant_batch_matmul_v4_transpose_fusion_pattern1");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto x2_scale = graphBuilder.CreateInput(2, "x2_scale", DT_FLOAT, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graphBuilder.CreateInput(3, "y_scale", DT_FLOAT, FORMAT_ND, shape_bias.GetDims());

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    // auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale,
    //                                           y_scale, x1_offset, x2_offset, y_offset, x2_table,
    //                                           DT_BF16, -1, false, false);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(
        x1, transpose_x2, nullptr, nullptr, transpose_x2_scale, y_scale, nullptr, nullptr, nullptr, nullptr, DT_BF16,
        -1, false, false);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quant_bmmv4});
    if (graph == nullptr) {
        FAIL() << "BuildAndReset returned nullptr";
        return;
    }
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmmv4_test1");

    // InferShape before running pass (same as original framework)
    std::vector<Shape> inputShapes = {x1_shape, x2_shape, x2_scale_shape, shape_bias};
    GeUtils::InferShape(*graph, inputShapes);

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
    EXPECT_EQ(node_count, 6);
}

/*!
 * 测试用例: quant_bmm_v4_with_x2_transpose
 * 继承自旧框架测试用例: quant_batchmatmul_v4_transpose_fusion_pass_test::quant_bmm_v4_with_x2_transpose
 *
 * 场景描述:
 * - x1: FLOAT8_E4M3FN格式，动态shape (-1, -1)
 * - x2: FLOAT4_E2M1格式，动态shape (-1, -1)，经过Transpose节点
 * - x2_scale: FLOAT16格式，动态shape (-1)，经过Transpose节点
 * - y_scale: UINT64格式，动态shape (-1)
 * - 输出: BF16格式，动态shape (-1, -1)
 *
 * 期望结果: Transpose节点被融合消除，QuantBatchMatmulV4节点的transpose_x2属性翻转
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_x2_transpose_shape_check)
{
    std::vector<int64_t> dimsX1{128, 256};
    std::vector<int64_t> dimsX2{64, 256};
    std::vector<int64_t> dimsX2Scale{64};
    std::vector<int64_t> dimsYScale{64};
    std::vector<int64_t> dimsY{128, 64};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape x2ScaleShape(dimsX2Scale);
    Shape yScaleShape(dimsYScale);
    Shape yShape(dimsY);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_shape_check");

    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(2, "x2_scale", DT_FLOAT, FORMAT_ND, x2ScaleShape.GetDims());
    auto yScale = graphBuilder.CreateInput(3, "y_scale", DT_FLOAT, FORMAT_ND, yScaleShape.GetDims());

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2Scale = es::Transpose(x2Scale, permX2ScaleTensor);

    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, nullptr, nullptr, transposeX2Scale, yScale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});
    ASSERT_NE(graph, nullptr);

    std::vector<Shape> inputShapes = {x1Shape, x2Shape, x2ScaleShape, yScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
            TensorDesc x2InputDesc;
            EXPECT_EQ(node.GetInputDesc(1, x2InputDesc), GRAPH_SUCCESS);
            Shape x2InputShape = x2InputDesc.GetShape();
            EXPECT_EQ(x2InputShape.GetDim(0), 64);
            EXPECT_EQ(x2InputShape.GetDim(1), 256);

            TensorDesc x2ScaleInputDesc;
            EXPECT_EQ(node.GetInputDesc(4, x2ScaleInputDesc), GRAPH_SUCCESS);
            Shape x2ScaleInputShape = x2ScaleInputDesc.GetShape();
            EXPECT_EQ(x2ScaleInputShape.GetDim(0), 64);

            bool transposeX2 = false;
            EXPECT_EQ(node.GetAttr("transpose_x2", transposeX2), GRAPH_SUCCESS);
            EXPECT_EQ(transposeX2, true);
        }
    }
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_x2_transpose_inherited)
{
    // 动态shape定义
    std::vector<int64_t> dimsX1{-1, -1};
    std::vector<int64_t> dimsX2{-1, -1};
    std::vector<int64_t> dimsX2Scale{-1};
    std::vector<int64_t> dimsYScale{-1};
    std::vector<int64_t> dimsY{-1, -1};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape x2ScaleShape(dimsX2Scale);
    Shape yScaleShape(dimsYScale);
    Shape yShape(dimsY);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_with_x2_transpose");

    // 创建输入节点
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(2, "x2_scale", DT_FLOAT16, FORMAT_ND, x2ScaleShape.GetDims());
    auto yScale = graphBuilder.CreateInput(3, "y_scale", DT_UINT64, FORMAT_ND, yScaleShape.GetDims());

    // 创建Transpose节点处理x2
    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    // 创建Transpose节点处理x2Scale
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2Scale = es::Transpose(x2Scale, permX2ScaleTensor);

    // 创建QuantBatchMatmulV4节点
    // 注意：旧用例中只有x1, x2(经过transpose), x2_scale, y_scale四个输入
    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, nullptr, nullptr, transposeX2Scale, yScale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});
    if (graph == nullptr) {
        FAIL() << "BuildAndReset returned nullptr";
        return;
    }
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_before_fusion_quant_bmm_v4_with_x2_transpose");

    // InferShape before running pass (same as original framework)
    std::vector<Shape> inputShapes = {x1Shape, x2Shape, x2ScaleShape, yScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_after_fusion_quant_bmm_v4_with_x2_transpose");

    // 验证Transpose节点被消除
    bool findTranspose = false;
    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_x2_transpose_scale_reshape)
{
    // 静态shape定义
    std::vector<int64_t> dimsX1{3, 32};
    std::vector<int64_t> dimsX2{5, 32};
    std::vector<int64_t> dimsX2Scale{5, 1};
    std::vector<int64_t> dimsYScale{1, 5};
    std::vector<int64_t> dimsY{3, 5};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape x2ScaleShape(dimsX2Scale);
    Shape yScaleShape(dimsYScale);
    Shape yShape(dimsY);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_with_x2_transpose");

    // 创建输入节点
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(2, "x2_scale", DT_FLOAT16, FORMAT_ND, x2ScaleShape.GetDims());
    auto yScale = graphBuilder.CreateInput(3, "y_scale", DT_UINT64, FORMAT_ND, yScaleShape.GetDims());

    // 创建Transpose节点处理x2
    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    // 创建Transpose节点处理x2Scale
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 5}), permShape, DT_INT32, FORMAT_ND);
    auto reshapeX2Scale = es::Reshape(x2Scale, permX2ScaleTensor);

    // 创建QuantBatchMatmulV4节点
    // 注意：旧用例中只有x1, x2(经过transpose), x2_scale, y_scale四个输入
    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, nullptr, nullptr, reshapeX2Scale, yScale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});
    if (graph == nullptr) {
        FAIL() << "BuildAndReset returned nullptr";
        return;
    }
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_before_fusion_quant_bmm_v4_with_x2_transpose");

    // InferShape before running pass (same as original framework)
    std::vector<Shape> inputShapes = {x1Shape, x2Shape, x2ScaleShape, yScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_after_fusion_quant_bmm_v4_with_x2_transpose");

    // 验证Transpose节点被消除
    bool findTranspose = false;
    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

/*!
 * 测试用例: quant_bmm_v4_with_x2_dynamic_reshape
 * 继承自旧框架测试用例: quant_batchmatmul_v4_transpose_fusion_pass_test::quant_bmm_v4_with_x2_dynamic_reshape
 *
 * 场景描述:
 * - x1: FLOAT8_E4M3FN格式，动态shape (-1, -1)
 * - x2: FLOAT4_E2M1格式，动态shape (-1, -1)，经过Transpose节点
 * - x2_scale: FLOAT16格式，动态shape (1, -1)，经过Reshape链处理
 *   Reshape链: x2_scale -> Shape -> Gather -> Pack -> Reshape
 * - y_scale: UINT64格式，动态shape (-1)
 * - 输出: BF16格式，动态shape (-1, -1)
 *
 * 期望结果: Transpose和Reshape节点都被融合消除
 *
 * 注意: 此用例测试动态shape场景下的复杂融合链，新框架可能需要Pattern5支持
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_x2_dynamic_pack_reshape_inherited)
{
    // 动态shape定义
    std::vector<int64_t> dimsX1{-1, -1};
    std::vector<int64_t> dimsX2{-1, -1};
    std::vector<int64_t> dimsX2Scale{1, -1}; // (1, -1) 用于触发reshape场景
    std::vector<int64_t> dimsYScale{-1};
    std::vector<int64_t> dimsY{-1, -1};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape x2ScaleShape(dimsX2Scale);
    Shape yScaleShape(dimsYScale);
    Shape yShape(dimsY);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_with_x2_dynamic_pack_reshape");

    // 创建输入节点
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(2, "x2_scale", DT_FLOAT16, FORMAT_ND, x2ScaleShape.GetDims());
    auto yScale = graphBuilder.CreateInput(3, "y_scale", DT_UINT64, FORMAT_ND, yScaleShape.GetDims());

    // 创建Transpose节点处理x2
    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);

    // 创建Reshape链处理x2_scale (动态shape场景)
    // x2_scale -> Shape -> Gather -> Pack -> Reshape
    // 注意：这个场景在新框架中可能需要Pattern5的支持
    auto shapeX2Scale = es::Shape(x2Scale);

    // Gather节点 - 从shape中提取维度信息
    std::vector<int64_t> indicesShape{1};
    auto indicesTensor = graphBuilder.CreateConst(std::vector<int32_t>({1}), indicesShape, DT_INT32, FORMAT_ND);
    auto gatherX2Scale = es::Gather(shapeX2Scale, indicesTensor, 0);

    // Pack节点 - 打包维度信息
    auto packX2Scale = es::Pack(std::vector<es::EsTensorHolder>({gatherX2Scale}));

    // Reshape节点 - 使用Pack输出作为shape参数
    auto reshapeX2Scale = es::Reshape(x2Scale, packX2Scale);

    // 创建QuantBatchMatmulV4节点
    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, nullptr, nullptr, reshapeX2Scale, yScale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_before_fusion_quant_bmm_v4_with_x2_dynamic_pack_reshape");

    // InferShape before running pass (same as original framework)
    std::vector<Shape> inputShapes = {x1Shape, x2Shape, x2ScaleShape, yScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, passContext);

    // 注意：动态reshape场景可能需要额外的Pattern支持
    // 如果当前实现不支持，状态可能是NOT_CHANGED
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_after_fusion_quant_bmm_v4_with_x2_dynamic_pack_reshape");

    // 验证Transpose、Reshape、Pack、Gather、Shape节点是否被消除
    bool findTranspose = false;
    bool findReshape = false;
    bool findPack = false;
    bool findGather = false;
    bool findShape = false;
    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "Reshape") {
            findReshape = true;
        }
        if (type == "Pack") {
            findPack = true;
        }
        if (type == "Gather") {
            findGather = true;
        }
        if (type == "Shape") {
            findShape = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }

    // 动态reshape场景期望融合成功，所有中间节点都应被消除
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findReshape, false);
    EXPECT_EQ(findPack, false);
    EXPECT_EQ(findGather, false);
    EXPECT_EQ(findShape, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

/*!
 * 测试用例: quant_bmm_v4_with_pack_const_input
 *
 * 场景描述:
 * - Pack节点上有额外的Const输入（模拟真实场景）
 * - 图结构: x2_scale -> Shape -> Gather -> Pack(with Const input) -> Reshape
 *
 * 期望结果: 融合应该仍然成功，因为Pack的Const输入不影响融合逻辑
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_pack_const_input)
{
    std::vector<int64_t> dimsX1{-1, -1};
    std::vector<int64_t> dimsX2{-1, -1};
    std::vector<int64_t> dimsX2Scale{1, -1};
    std::vector<int64_t> dimsYScale{-1};
    std::vector<int64_t> dimsY{-1, -1};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape x2ScaleShape(dimsX2Scale);
    Shape yScaleShape(dimsYScale);
    Shape yShape(dimsY);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_with_pack_const_input");

    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(2, "x2_scale", DT_FLOAT16, FORMAT_ND, x2ScaleShape.GetDims());
    auto yScale = graphBuilder.CreateInput(3, "y_scale", DT_UINT64, FORMAT_ND, yScaleShape.GetDims());

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);

    auto shapeX2Scale = es::Shape(x2Scale);

    std::vector<int64_t> indicesShape{1};
    auto indicesTensor = graphBuilder.CreateConst(std::vector<int32_t>({1}), indicesShape, DT_INT32, FORMAT_ND);
    auto gatherX2Scale = es::Gather(shapeX2Scale, indicesTensor, 0);

    // 创建一个Const节点连接到Pack（模拟真实场景中的axis值等）
    std::vector<int64_t> constShape{1};
    auto constForPack = graphBuilder.CreateConst(std::vector<int32_t>({0}), constShape, DT_INT32, FORMAT_ND);

    // Pack节点 - 包含Gather和Const两个输入
    auto packX2Scale = es::Pack(std::vector<es::EsTensorHolder>({constForPack, gatherX2Scale}));

    auto reshapeX2Scale = es::Reshape(x2Scale, packX2Scale);

    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, nullptr, nullptr, reshapeX2Scale, yScale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_before_fusion_pack_const");

    // InferShape before running pass (same as original framework)
    std::vector<Shape> inputShapes = {x1Shape, x2Shape, x2ScaleShape, yScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, passContext);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_after_fusion_pack_const");

    bool findTranspose = false;
    bool findReshape = false;
    bool findQuantBatchMatmulV4 = false;
    bool findPack = false;
    bool findGather = false;
    bool findShape = false;
    bool findConst = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "Reshape") {
            findReshape = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
        if (type == "Pack") {
            findPack = true;
        }
        if (type == "Gather") {
            findGather = true;
        }
        if (type == "Shape") {
            findShape = true;
        }
        if (type == "Const") {
            findConst = true;
        }
    }

    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findReshape, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_EQ(findPack, false);
    EXPECT_EQ(findGather, false);
    EXPECT_EQ(findShape, false);
    std::cout << "findConst: " << findConst << std::endl;
}

/*!
 * 测试用例: quant_bmm_v4_with_bias_and_y_scale
 * 场景: x2来自Transpose, x2_scale来自Transpose, 同时有bias和y_scale
 * 期望: 融合成功，保留bias和y_scale
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_bias_and_y_scale)
{
    std::vector<int64_t> dimsX1{128, 256};
    std::vector<int64_t> dimsX2{64, 256};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsX2Scale{64, 1};
    std::vector<int64_t> dimsYScale{64};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape biasShape(dimsBias);
    Shape x2ScaleShape(dimsX2Scale);
    Shape yScaleShape(dimsYScale);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_with_bias_and_y_scale");

    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto bias = graphBuilder.CreateInput(2, "bias", DT_FLOAT, FORMAT_ND, biasShape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, x2ScaleShape.GetDims());
    auto yScale = graphBuilder.CreateInput(4, "y_scale", DT_FLOAT, FORMAT_ND, yScaleShape.GetDims());

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2Scale = es::Transpose(x2Scale, permX2ScaleTensor);

    // qbmmv4(x1, x2_transposed, bias, null, x2_scale_transposed, y_scale)
    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, bias, es::EsTensorHolder(), transposeX2Scale, yScale, es::EsTensorHolder(),
        es::EsTensorHolder(), es::EsTensorHolder(), es::EsTensorHolder(), DT_BF16, -1, false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});

    std::vector<Shape> inputShapes = {x1Shape, x2Shape, biasShape, x2ScaleShape, yScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findTranspose = false;
    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }

    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

/*!
 * 测试用例: quant_bmm_v4_with_x1_scale
 * 场景: x2来自Transpose, x2_scale来自Transpose, 同时有x1_scale
 * 期望: 融合成功，保留x1_scale
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_x1_scale)
{
    std::vector<int64_t> dimsX1{128, 256};
    std::vector<int64_t> dimsX2{64, 256};
    std::vector<int64_t> dimsX1Scale{128};
    std::vector<int64_t> dimsX2Scale{64, 1};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape x1ScaleShape(dimsX1Scale);
    Shape x2ScaleShape(dimsX2Scale);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_with_x1_scale");

    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto x1Scale = graphBuilder.CreateInput(2, "x1_scale", DT_FLOAT, FORMAT_ND, x1ScaleShape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(3, "x2_scale", DT_FLOAT, FORMAT_ND, x2ScaleShape.GetDims());

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2Scale = es::Transpose(x2Scale, permX2ScaleTensor);

    // qbmmv4(x1, x2_transposed, null, x1_scale, x2_scale_transposed, null)
    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, es::EsTensorHolder(), x1Scale, transposeX2Scale, es::EsTensorHolder(), es::EsTensorHolder(),
        es::EsTensorHolder(), es::EsTensorHolder(), es::EsTensorHolder(), DT_BF16, -1, false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});

    std::vector<Shape> inputShapes = {x1Shape, x2Shape, x1ScaleShape, x2ScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_quant_bmm_v4_with_x1_scale");
    Status status = pass.Run(graph, passContext);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_quant_bmm_v4_with_x1_scale");
    EXPECT_EQ(status, SUCCESS);

    bool findTranspose = false;
    bool findQuantBatchMatmulV4 = false;
    size_t quantBmmv4InputCount = 0;
    bool hasX1ScaleInput = false;
    bool transposeX2Attr = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
            quantBmmv4InputCount = node.GetInputsSize();
            auto x1ScaleNode = node.GetInDataNodesAndPortIndexs(3).first;
            hasX1ScaleInput = (x1ScaleNode != nullptr);
            node.GetAttr("transpose_x2", transposeX2Attr);
        }
    }

    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
    EXPECT_GE(quantBmmv4InputCount, 4);
    EXPECT_EQ(hasX1ScaleInput, true);
    EXPECT_EQ(transposeX2Attr, true);
}

/*!
 * 测试用例: quant_bmm_v4_with_all_optional_inputs
 * 场景: x2来自Transpose, x2_scale来自Transpose, 同时有bias, x1_scale, y_scale
 * 期望: 融合成功，保留所有可选输入
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassTest, quant_bmm_v4_with_all_optional_inputs)
{
    std::vector<int64_t> dimsX1{128, 256};
    std::vector<int64_t> dimsX2{64, 256};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsX1Scale{128};
    std::vector<int64_t> dimsX2Scale{64, 1};
    std::vector<int64_t> dimsYScale{64};

    Shape x1Shape(dimsX1);
    Shape x2Shape(dimsX2);
    Shape biasShape(dimsBias);
    Shape x1ScaleShape(dimsX1Scale);
    Shape x2ScaleShape(dimsX2Scale);
    Shape yScaleShape(dimsYScale);

    auto graphBuilder = es::EsGraphBuilder("quant_bmm_v4_with_all_optional_inputs");

    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1Shape.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2Shape.GetDims());
    auto bias = graphBuilder.CreateInput(2, "bias", DT_FLOAT, FORMAT_ND, biasShape.GetDims());
    auto x1Scale = graphBuilder.CreateInput(3, "x1_scale", DT_FLOAT, FORMAT_ND, x1ScaleShape.GetDims());
    auto x2Scale = graphBuilder.CreateInput(4, "x2_scale", DT_FLOAT, FORMAT_ND, x2ScaleShape.GetDims());
    auto yScale = graphBuilder.CreateInput(5, "y_scale", DT_FLOAT, FORMAT_ND, yScaleShape.GetDims());

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2Scale = es::Transpose(x2Scale, permX2ScaleTensor);

    // qbmmv4(x1, x2_transposed, bias, x1_scale, x2_scale_transposed, y_scale)
    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, bias, x1Scale, transposeX2Scale, yScale, es::EsTensorHolder(), es::EsTensorHolder(),
        es::EsTensorHolder(), es::EsTensorHolder(), DT_BF16, -1, false, false, 32);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quantBmmv4});

    std::vector<Shape> inputShapes = {x1Shape, x2Shape, biasShape, x1ScaleShape, x2ScaleShape, yScaleShape};
    GeUtils::InferShape(*graph, inputShapes);

    CustomPassContext passContext;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findTranspose = false;
    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }

    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

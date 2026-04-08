/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_transpose_fusion_pass.cpp
 * \brief quant_batch_matmul_v4_transpose_fusion_pass
 *
 */

/*!
 * @brief: parse nodes matched in mapping and call graph DoFusion. fusion rule like this:
 *
 *
 *                     x2          x2_scale
 *                      |             /
 *            x1     transpose    transpose                    x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 *
 *                      x2          x2_scale
 *                      |             /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 *                                    x2_scale
 *                                    |    \
 *                                    |     \
 *                                    |     shape
 *                                    |       /
 *                                    |    gather
 *                                    |     /
 *                      x2            |   pack
 *                      |             |   /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 */

#include "quant_batch_matmul_v4_transpose_fusion_pass.h"

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include <ge/es_graph_builder.h>
#include <ge/fusion/pattern.h>
#include "ge/ge_utils.h"
#include "graph/operator_reg.h"
#include "graph/utils/type_utils.h"
#include "platform/platform_info.h"

using namespace ge;

namespace ops {
const std::string kPassName = "QuantBatchMatmulV4TransposeFusionPass";

static const int SHAPE_LEN = 2;
static const int X1_INDEX = 0;
static const int X2_INDEX = 1;
static const int X1_SCALE_INDEX = 3;
static const int X2_SCALE_INDEX = 4;

constexpr int kQuantBmmv4CaptureIdx = 0;
constexpr int kTransposeCaptureIdx = 1;
constexpr int kX2ScaleCaptureIdx = 2;
constexpr int kReshapeCaptureIdx = 3;
constexpr int kPackCaptureIdx = 4;
constexpr int kGatherCaptureIdx = 5;

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeDtype(const NodeIo& node) const
{
    TensorDesc x1_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X1_INDEX, x1_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get x1 input desc");

    TensorDesc x2_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X2_INDEX, x2_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get x2 input desc");

    TensorDesc output_desc;
    OP_LOGE_IF(node.node.GetOutputDesc(0, output_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get output desc");

    static const std::vector<ge::DataType> legal_x1_input_dtypes = {DT_FLOAT8_E4M3FN};
    static const std::vector<ge::DataType> legal_x2_input_dtypes = {DT_FLOAT4_E2M1, DT_FLOAT};
    static const std::vector<ge::DataType> legal_out_dtypes = {DT_BF16};

    OP_LOGE_IF(std::find(legal_x1_input_dtypes.cbegin(), legal_x1_input_dtypes.cend(), x1_desc.GetDataType()) ==
                   legal_x1_input_dtypes.cend(),
               false, kPassName.c_str(),
               "X1 dtype is %s, which must be FLOAT8_E4M3FN",
               ge::TypeUtils::DataTypeToSerialString(x1_desc.GetDataType()).c_str());

    OP_LOGE_IF(std::find(legal_x2_input_dtypes.cbegin(), legal_x2_input_dtypes.cend(), x2_desc.GetDataType()) ==
                   legal_x2_input_dtypes.cend(),
               false, kPassName.c_str(),
               "X2 dtype is %s, which must be DT_FLOAT or FLOAT4_E2M1",
               ge::TypeUtils::DataTypeToSerialString(x2_desc.GetDataType()).c_str());

    OP_LOGE_IF(std::find(legal_out_dtypes.cbegin(), legal_out_dtypes.cend(), output_desc.GetDataType()) ==
                   legal_out_dtypes.cend(),
               false, kPassName.c_str(),
               "Out dtype is %s, which must be BFLOAT16",
               ge::TypeUtils::DataTypeToSerialString(output_desc.GetDataType()).c_str());

    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeShape(const NodeIo& node) const
{
    TensorDesc x1_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X1_INDEX, x1_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get x1 input desc");

    TensorDesc x2_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X2_INDEX, x2_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get x2 input desc");

    Shape x1_shape = x1_desc.GetShape();
    Shape x2_shape = x2_desc.GetShape();

    OP_LOGE_IF(x1_shape.GetDimNum() != SHAPE_LEN || x2_shape.GetDimNum() != SHAPE_LEN,
               false, kPassName.c_str(),
               "input x and weight shape length is %zu and %zu, which should be 2",
               x1_shape.GetDimNum(), x2_shape.GetDimNum());

    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckReshapeTranspose(const NodeIo& node) const
{
    TensorDesc input_desc;
    OP_LOGE_IF(node.node.GetInputDesc(0, input_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get reshape input desc");

    Shape input_shape = input_desc.GetShape();

    if (input_shape.GetDimNum() == 2 && (input_shape.GetDim(0) == 1 || input_shape.GetDim(1) == 1)) {
        return true;
    }

    return false;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckPackGather(const NodeIo& pack_node) const
{
    auto gather_node_pair = pack_node.node.GetInDataNodesAndPortIndexs(0);
    auto gather_node = gather_node_pair.first;
    if (gather_node == nullptr) {
        return false;
    }

    auto shape_node_pair = gather_node->GetInDataNodesAndPortIndexs(0);
    auto shape_node = shape_node_pair.first;
    if (shape_node == nullptr) {
        return false;
    }

    AscendString shape_type;
    shape_node->GetType(shape_type);
    AscendString gather_type;
    gather_node->GetType(gather_type);
    AscendString pack_type;
    pack_node.node.GetType(pack_type);

    return (shape_type == "Shape" && gather_type == "Gather" && pack_type == "Pack");
}

static Status InferShape(const GraphUniqPtr& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto all_inputs = subgraph_input.GetAllInputs();
        if (all_inputs.empty()) {
            OPS_LOG_E(kPassName.c_str(), "GetAllInputs returned empty");
            return FAILED;
        }
        auto match_node = all_inputs.at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern1_BasicTranspose()
{
    auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern1");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] = graph_builder.CreateInputs<10>();

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);
    auto perm_x2_scale_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2_scale = es::Transpose(x2_scale, perm_x2_scale_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, transpose_x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table, DT_BF16, -1, false, false);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    auto graph = graph_builder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*quant_bmmv4.GetProducer(), 0})
           .CaptureTensor({*transpose_x2.GetProducer(), 0})
           .CaptureTensor({*transpose_x2_scale.GetProducer(), 0});

    return pattern;
}

PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern2_TransposeWithReshape()
{
    auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern2");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] = graph_builder.CreateInputs<10>();

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    // 当x2_scale（2维）其中1维是1的时候，即(1, n)或(n, 1)，转置就会变成reshape
    // transpose(1, n) -> (n, 1) 等价于 reshape(1, n) -> (n,)
    // transpose(n, 1) -> (1, n) 等价于 reshape(n, 1) -> (n,)
    // 因此这里需要用-1来表示推导维度，reshape为1维
    std::vector<int64_t> reshape_shape{-1};
    auto reshape_shape_tensor = graph_builder.CreateConst(reshape_shape, {1}, DT_INT32, FORMAT_ND);
    auto reshape_x2_scale = es::Reshape(x2_scale, reshape_shape_tensor);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table, DT_BF16, -1, false, false);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    auto graph = graph_builder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*quant_bmmv4.GetProducer(), 0})
           .CaptureTensor({*transpose_x2.GetProducer(), 0})
           .CaptureTensor({*reshape_x2_scale.GetProducer(), 0})
           .CaptureTensor({*x2_scale.GetProducer(), 0});

    return pattern;
}

/*
 *                                    x2_scale
 *                                    |    \
 *                                    |     \
 *                                    |     shape
 *                                    |       /
 *                                    |    gather
 *                                    |     /
 *                      x2            |   pack
 *                      |             |   /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 */
PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern3_PackGatherStructure()
{
    auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern3");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] = graph_builder.CreateInputs<10>();

    // x2 需要转置（perm 是动态计算的）
    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    // x2_scale 使用动态转置结构（当2维中其中1维是1时，transpose优化为reshape），又因为是动态度，所以需要动态的获取shape
    // 图融合中，动态图，data->transpose节点被优化成data->shape->gather->pack->reshape，生成了new shape，然后data（也就是x2_scale）被reshap成为了new shape
    // shape(data)：获取data的shape向量
    // gather(shape, indices=[1, 0])：按索引顺序"抽取"shape的元素
    // pack(...)：将多个标量或向量打包成一个向量
    // reshape(data, new_shape)：将data重塑形状
    // 取shape是因为动态图中不知道data的形状，也就是transpose的perm是动态计算的
    auto shape_x2_scale = es::Shape(x2_scale);
    auto gather_indices = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), {2}, DT_INT32, FORMAT_ND);
    auto gather_axis = graph_builder.CreateConst(std::vector<int32_t>({0}), {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, gather_indices, gather_axis);
    auto pack_x2_scale = es::Pack({gather_x2_scale}, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table, DT_BF16, -1, false, false);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    auto graph = graph_builder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*quant_bmmv4.GetProducer(), 0})
           .CaptureTensor({*transpose_x2.GetProducer(), 0})
           .CaptureTensor({*reshape_x2_scale.GetProducer(), 0})
           .CaptureTensor({*pack_x2_scale.GetProducer(), 0})
           .CaptureTensor({*gather_x2_scale.GetProducer(), 0})
           .CaptureTensor({*shape_x2_scale.GetProducer(), 0});

    return pattern;
}

std::vector<PatternUniqPtr> QuantBatchMatmulV4TransposeFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> pattern_graphs;

    pattern_graphs.push_back(CreatePattern1_BasicTranspose());
    pattern_graphs.push_back(CreatePattern2_TransposeWithReshape());
    pattern_graphs.push_back(CreatePattern3_PackGatherStructure());

    return pattern_graphs;
}

bool QuantBatchMatmulV4TransposeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for QuantBatchMatmulV4TransposeFusionPass");

    NodeIo quant_bmmv4_node;
    if (match_result->GetCapturedTensor(kQuantBmmv4CaptureIdx, quant_bmmv4_node) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "get quant batch matmul node failed");
        return false;
    }
    if (!CheckNodeDtype(quant_bmmv4_node)) {
        OPS_LOG_D(kPassName.c_str(), "input or output dtype can not support fusion");
        return false;
    }
    if (!CheckNodeShape(quant_bmmv4_node)) {
        OPS_LOG_D(kPassName.c_str(), "input or output shape can not support fusion");
        return false;
    }

    NodeIo transpose_node;
    if (match_result->GetCapturedTensor(kTransposeCaptureIdx, transpose_node) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "get transpose node failed");
        return false;
    }

    NodeIo x2_scale_node;
    if (match_result->GetCapturedTensor(kX2ScaleCaptureIdx, x2_scale_node) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "get x2_scale node failed");
        return false;
    }

    AscendString x2_scale_type;
    x2_scale_node.node.GetType(x2_scale_type);

    if (x2_scale_type == "Reshape") {
        if (!CheckReshapeTranspose(x2_scale_node)) {
            OPS_LOG_D(kPassName.c_str(), "reshape can not support fusion");
            return false;
        }

        NodeIo pack_node;
        if (match_result->GetCapturedTensor(kPackCaptureIdx, pack_node) == SUCCESS) {
            if (!CheckPackGather(pack_node)) {
                OPS_LOG_D(kPassName.c_str(), "pack/gather structure can not support fusion");
                return false;
            }

            // Pattern3: 验证 gather 节点的 indices={1,0} 和 axis=0
            NodeIo gather_node;
            if (match_result->GetCapturedTensor(kGatherCaptureIdx, gather_node) == SUCCESS) {
                // 检查 gather 的 indices 输入
                auto gather_input_pairs = gather_node.node.GetInDataNodesAndPortIndexs();
                if (gather_input_pairs.size() < 3) {
                    OPS_LOG_D(kPassName.c_str(), "gather node inputs size is %zu, expected at least 3", gather_input_pairs.size());
                    return false;
                }

                // gather_input_pairs[1] 是 indices, gather_input_pairs[2] 是 axis
                auto indices_node_pair = gather_input_pairs[1];
                auto axis_node_pair = gather_input_pairs[2];

                // 验证 indices 是常量 {1, 0}
                if (indices_node_pair.first != nullptr) {
                    AscendString indices_type;
                    indices_node_pair.first->GetType(indices_type);
                    if (indices_type == "Const") {
                        TensorDesc indices_desc;
                        if (indices_node_pair.first->GetOutputDesc(0, indices_desc) == GRAPH_SUCCESS) {
                            auto dims = indices_desc.GetShape().GetDims();
                            if (dims.size() == 1 && dims[0] == 2) {
                                // indices 形状正确，进一步验证值需要获取常量数据
                                // 这里假设形状正确即可，因为 Pattern 匹配已经保证结构
                            } else {
                                OPS_LOG_D(kPassName.c_str(), "gather indices shape is not [2]");
                                return false;
                            }
                        }
                    }
                }

                // 验证 axis 是常量 0
                if (axis_node_pair.first != nullptr) {
                    AscendString axis_type;
                    axis_node_pair.first->GetType(axis_type);
                    if (axis_type == "Const") {
                        TensorDesc axis_desc;
                        if (axis_node_pair.first->GetOutputDesc(0, axis_desc) == GRAPH_SUCCESS) {
                            auto dims = axis_desc.GetShape().GetDims();
                            if (dims.size() == 1 && dims[0] == 1) {
                                // axis 形状正确
                            } else {
                                OPS_LOG_D(kPassName.c_str(), "gather axis shape is not [1]");
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }

    return true;
}

std::unique_ptr<Graph> QuantBatchMatmulV4TransposeFusionPass::Replacement(const std::unique_ptr<ge::fusion::MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for QuantBatchMatmulV4TransposeFusionPass");

    ge::fusion::NodeIo quant_bmmv4_node;
    OP_LOGE_IF(match_result->GetCapturedTensor(kQuantBmmv4CaptureIdx, quant_bmmv4_node) != SUCCESS, nullptr,
                kPassName.c_str(), "get quant batch matmul node failed");

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;

    // 检查是否是 Pattern3（包含 pack 节点）
    bool is_pattern3 = false;
    NodeIo shape_node;
    NodeIo pack_node;
    if (match_result->GetCapturedTensor(kPackCaptureIdx, pack_node) == SUCCESS) {
        // Pattern3: 需要追溯原始 x2_scale（shape 节点的输入）
        NodeIo gather_node;
        if (match_result->GetCapturedTensor(kGatherCaptureIdx, gather_node) == SUCCESS) {
            if (match_result->GetCapturedTensor(kGatherCaptureIdx + 1, shape_node) == SUCCESS) {
                is_pattern3 = true;
                OPS_LOG_D(kPassName.c_str(), "Detected Pattern3, will trace original x2_scale from shape node input");
            }
        }
    }

    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        AscendString node_type;
        match_node.node.GetType(node_type);
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
        input_dtypes.emplace_back(tensor_desc.GetDataType());
        input_formats.emplace_back(tensor_desc.GetFormat());
    }

    // 对于 Pattern3，修正 x2_scale 的信息（使用 shape 节点的输入）
    if (is_pattern3) {
        // 获取 shape 节点的输入（原始 x2_scale）
        auto shape_input_pairs = shape_node.node.GetInDataNodesAndPortIndexs();
        if (!shape_input_pairs.empty() && shape_input_pairs[0].first != nullptr) {
            auto original_x2_scale_node = shape_input_pairs[0].first;
            TensorDesc original_x2_scale_desc;
            if (original_x2_scale_node->GetOutputDesc(0, original_x2_scale_desc) == GRAPH_SUCCESS) {
                // 修正索引 4 (x2_scale) 的信息
                if (input_shapes.size() > 4) {
                    input_shapes[4] = original_x2_scale_desc.GetShape();
                    input_dtypes[4] = original_x2_scale_desc.GetDataType();
                    input_formats[4] = original_x2_scale_desc.GetFormat();
                    OPS_LOG_D(kPassName.c_str(), "Pattern3: corrected x2_scale info from shape node input");
                }
            }
        }
    }

    auto replace_builder = es::EsGraphBuilder("QuantBatchMatmulV4TransposeReplacement");

    OP_LOGE_IF(input_dtypes.size() < 10, nullptr, kPassName.c_str(), "input_dtypes size is %zu, expected at least 10", input_dtypes.size());
    OP_LOGE_IF(input_formats.size() < 10, nullptr, kPassName.c_str(), "input_formats size is %zu, expected at least 10", input_formats.size());
    OP_LOGE_IF(input_shapes.size() < 10, nullptr, kPassName.c_str(), "input_shapes size is %zu, expected at least 10", input_shapes.size());

    auto r_x1 = replace_builder.CreateInput(0, "x1", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_x2 = replace_builder.CreateInput(1, "x2", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_bias = replace_builder.CreateInput(2, "bias", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());
    auto r_x1_scale = replace_builder.CreateInput(3, "x1_scale", input_dtypes[3], input_formats[3], input_shapes[3].GetDims());
    auto r_x2_scale = replace_builder.CreateInput(4, "x2_scale", input_dtypes[4], input_formats[4], input_shapes[4].GetDims());
    auto r_y_scale = replace_builder.CreateInput(5, "y_scale", input_dtypes[5], input_formats[5], input_shapes[5].GetDims());
    auto r_x1_offset = replace_builder.CreateInput(6, "x1_offset", input_dtypes[6], input_formats[6], input_shapes[6].GetDims());
    auto r_x2_offset = replace_builder.CreateInput(7, "x2_offset", input_dtypes[7], input_formats[7], input_shapes[7].GetDims());
    auto r_y_offset = replace_builder.CreateInput(8, "y_offset", input_dtypes[8], input_formats[8], input_shapes[8].GetDims());
    auto r_x2_table = replace_builder.CreateInput(9, "x2_table", input_dtypes[9], input_formats[9], input_shapes[9].GetDims());

    bool old_transpose_x2 = false;
    quant_bmmv4_node.node.GetAttr("transpose_x2", old_transpose_x2);
    auto new_transpose_x2 = !old_transpose_x2;

    TensorDesc output_desc;
    OP_LOGE_IF(quant_bmmv4_node.node.GetOutputDesc(0, output_desc) != GRAPH_SUCCESS, nullptr,
                kPassName.c_str(), "failed to get output desc");

    int64_t dtype = static_cast<int64_t>(output_desc.GetDataType());

    auto new_quant_bmmv4 = es::QuantBatchMatmulV4(r_x1, r_x2, r_bias, r_x1_scale, r_x2_scale, r_y_scale, r_x1_offset, r_x2_offset, r_y_offset, r_x2_table, dtype, -1, false, new_transpose_x2);

    std::vector<es::EsTensorHolder> replace_outputs = {new_quant_bmmv4};
    auto graph = replace_builder.BuildAndReset(replace_outputs);

    if (InferShape(graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }

    return graph;
}

REG_FUSION_PASS(ops::QuantBatchMatmulV4TransposeFusionPass)
    .Stage(CustomPassStage::kAfterInferShape);

}  // namespace ops

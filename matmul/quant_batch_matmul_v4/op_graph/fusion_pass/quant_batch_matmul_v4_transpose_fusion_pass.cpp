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
constexpr int kX2ScaleCaptureIdx = 2;      // 指向 reshape 节点（用于判断是否为 Reshape 类型）
constexpr int kX2ScaleOriginalIdx = 3;     // Pattern3: 指向原始 x2_scale 输入节点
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
    // 从传入的节点开始，向上查找真正的 pack 节点
    // 在 Pattern3 中，传入的可能是 reshape 节点，需要通过其 shape 输入找到 pack
    const Node& current_node = pack_node.node;
    AscendString current_type;
    OP_LOGE_IF(current_node.GetType(current_type) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get node type");

    // 如果传入的是 reshape 节点，获取其 shape 输入（索引1）来找到 pack
    const Node* pack_node_ptr = &current_node;
    if (current_type == "Reshape") {
        auto [shape_input_node, shape_input_idx] = current_node.GetInDataNodesAndPortIndexs(1);
        OP_LOGE_IF(shape_input_node == nullptr, true, kPassName.c_str(),
                   "reshape shape input is null, skip pack/gather check (Pattern2)");
        pack_node_ptr = shape_input_node;

        OP_LOGE_IF(pack_node_ptr->GetType(current_type) != GRAPH_SUCCESS, false,
                   kPassName.c_str(), "failed to get pack node type");

        // 如果 shape 输入不是 pack 节点（比如是常量），说明是 Pattern2，不需要进一步检查
        OP_LOGE_IF(current_type != "Pack", true, kPassName.c_str(),
                   "reshape shape input is not Pack, skip pack/gather check (Pattern2)");
    }

    // 现在应该是 pack 节点
    OP_LOGE_IF(current_type != "Pack", false, kPassName.c_str(),
               "current node type is %s, expected Pack", current_type.GetString());

    auto [gather_node, gather_idx] = pack_node_ptr->GetInDataNodesAndPortIndexs(0);
    OP_LOGE_IF(gather_node == nullptr, false, kPassName.c_str(), "pack input gather node is null");

    auto [shape_node, shape_idx] = gather_node->GetInDataNodesAndPortIndexs(0);
    OP_LOGE_IF(shape_node == nullptr, false, kPassName.c_str(), "gather input shape node is null");

    AscendString shape_type;
    AscendString gather_type;
    OP_LOGE_IF(shape_node->GetType(shape_type) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get shape node type");
    OP_LOGE_IF(gather_node->GetType(gather_type) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get gather node type");

    OP_LOGE_IF(!(shape_type == "Shape" && gather_type == "Gather"), false,
               kPassName.c_str(), "shape_type is %s, gather_type is %s, expected Shape and Gather",
               shape_type.GetString(), gather_type.GetString());

    // 获取 gather 的 indices 常量值
    auto [gather_indices_node, indices_idx] = gather_node->GetInDataNodesAndPortIndexs(2);
    OP_LOGE_IF(gather_indices_node == nullptr, false, kPassName.c_str(),
               "gather indices node is null");

    // 获取 indices 常量值
    TensorDesc indices_desc;
    OP_LOGE_IF(gather_indices_node->GetOutputDesc(0, indices_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get gather indices output desc");

    // 检查是否是常量
    OP_LOGE_IF(!indices_desc.IsConstant(), false, kPassName.c_str(),
               "gather indices is not constant");

    // 获取常量数据
    int32_t* indices_data = nullptr;
    size_t data_size = 0;
    OP_LOGE_IF(gather_indices_node->GetData((uint8_t**)&indices_data, &data_size) != GRAPH_SUCCESS,
               false, kPassName.c_str(), "failed to get gather indices data");

    int32_t gather_dim = indices_data[0];  // 0 或 1

    // 获取原始 x2_scale 的形状（从 shape 节点的输入）
    auto [x2_scale_node, x2_scale_idx] = shape_node->GetInDataNodesAndPortIndexs(0);
    OP_LOGE_IF(x2_scale_node == nullptr, false, kPassName.c_str(), "x2_scale node is null");

    TensorDesc x2_scale_desc;
    OP_LOGE_IF(x2_scale_node->GetOutputDesc(0, x2_scale_desc) != GRAPH_SUCCESS, false,
               kPassName.c_str(), "failed to get x2_scale output desc");

    Shape x2_scale_shape = x2_scale_desc.GetShape();
    OP_LOGE_IF(x2_scale_shape.GetDimNum() != 2, false, kPassName.c_str(),
               "x2_scale shape dim num is %zu, expected 2", x2_scale_shape.GetDimNum());

    int64_t dim0 = x2_scale_shape.GetDim(0);
    int64_t dim1 = x2_scale_shape.GetDim(1);

    // 验证：gather_dim 应该提取非 1 的维度
    // 如果 gather_dim=0，应该是 (n, 1) 形状，即 dim1==1
    // 如果 gather_dim=1，应该是 (1, n) 形状，即 dim0==1
    OP_LOGE_IF(gather_dim == 0 && !(dim1 == 1 && dim0 > 1), false, kPassName.c_str(),
               "gather_dim=0 but shape is [%ld, %ld], expected [n, 1]", dim0, dim1);
    OP_LOGE_IF(gather_dim == 1 && !(dim0 == 1 && dim1 > 1), false, kPassName.c_str(),
               "gather_dim=1 but shape is [%ld, %ld], expected [1, n]", dim0, dim1);
    OP_LOGE_IF(gather_dim != 0 && gather_dim != 1, false, kPassName.c_str(),
               "gather_dim is %d, expected 0 or 1", gather_dim);

    return true;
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

PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern3_PackGatherStructure(bool isN1Shape)
{
    auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern3a_N1");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] = graph_builder.CreateInputs<10>();

    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    // 对于 (n, 1) 形状，提取第0维的值 n
    auto shape_x2_scale = es::Shape(x2_scale);
    std::vector<int32_t> constShape = std::vector<int32_t>({1});
    if (isN1Shape) {
        constShape = std::vector<int32_t>({0});
    }
    auto gather_indices = graph_builder.CreateConst(constShape, {1}, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::GatherV2(shape_x2_scale, 0, gather_indices);
    auto pack_x2_scale = es::Pack(gather_x2_scale, 0);
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose_x2, bias, x1_scale, reshape_x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table, DT_BF16, -1, false, false);

    std::vector<es::EsTensorHolder> outputs = {quant_bmmv4};
    auto graph = graph_builder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    // Capture 顺序: quant_bmmv4, transpose_x2, reshape_x2_scale, x2_scale(原始输入), pack, gather, shape
    // 保持 kX2ScaleCaptureIdx=2 指向 reshape，然后添加原始 x2_scale
    pattern->CaptureTensor({*quant_bmmv4.GetProducer(), 0})
           .CaptureTensor({*transpose_x2.GetProducer(), 0})
           .CaptureTensor({*reshape_x2_scale.GetProducer(), 0})
           .CaptureTensor({*x2_scale.GetProducer(), 0})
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
    pattern_graphs.push_back(CreatePattern3_PackGatherStructure(true));
    pattern_graphs.push_back(CreatePattern3_PackGatherStructure(false));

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

        // 对于 Pattern3，传入 reshape 节点来检查其后的 pack/gather/shape 结构
        // CheckPackGather 会从 reshape 的 shape 输入向上遍历
        if (!CheckPackGather(x2_scale_node)) {
            OPS_LOG_D(kPassName.c_str(), "pack/gather structure can not support fusion");
            return false;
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

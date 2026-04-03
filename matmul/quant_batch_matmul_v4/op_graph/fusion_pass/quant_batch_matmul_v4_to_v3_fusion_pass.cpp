/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/inc/error_util.h"
#include "quant_batch_matmul_v4_to_v3_fusion_pass.h"
#include "es_nn_ops.h"
#include "ge/ge_utils.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "QuantBatchMatmulV4ToV3FusionPass";
const int64_t kCaptureTensorIdx = 0l;

} // namespace

std::vector<PatternUniqPtr> QuantBatchMatmulV4ToV3FusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for QuantBatchMatmulV4ToV3FusionPass");
    std::vector<PatternUniqPtr> patterns;

    auto graph_builder = es::EsGraphBuilder(kPassName.c_str());
    auto inputs = graph_builder.CreateInputs<8>();
    auto quant_batch_matmul_v4 = es::QuantBatchMatmulV4(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
        inputs[5], inputs[6], inputs[7]);

    auto graph = graph_builder.BuildAndReset({quant_batch_matmul_v4});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*quant_batch_matmul_v4.GetProducer(), 0});

    patterns.emplace_back(std::move(pattern));
    return patterns;
}

bool QuantBatchMatmulV4ToV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for QuantBatchMatmulV4ToV3FusionPass");

    NodeIo v4_node_io;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kCaptureTensorIdx, v4_node_io) != SUCCESS,
        false, kPassName.c_str(), "Failed to get captured tensor.");

    auto v4_node = v4_node_io.node;
    AscendString node_name;
    v4_node.GetName(node_name);

    TensorDesc x1_desc;
    v4_node.GetInputDesc(0, x1_desc);
    TensorDesc x2_desc;
    v4_node.GetInputDesc(1, x2_desc);
    TensorDesc output_desc;
    v4_node.GetOutputDesc(0, output_desc);

    DataType x1_dtype = x1_desc.GetDataType();
    DataType x2_dtype = x2_desc.GetDataType();
    DataType output_dtype = output_desc.GetDataType();

    bool is_v4_supported = (x1_dtype == DT_FLOAT8_E4M3FN) &&
                          ((x2_dtype == DT_FLOAT4_E2M1) || (x2_dtype == DT_FLOAT)) &&
                          ((output_dtype == DT_BF16) || (output_dtype == DT_FLOAT16));

    if (is_v4_supported) {
        OPS_LOG_D(kPassName.c_str(), "No need for fusion: x1=%d, x2=%d, output=%d",
                  x1_dtype, x2_dtype, output_dtype);
        return false;
    }

    TensorDesc x1_scale_desc;
    v4_node.GetInputDesc(3, x1_scale) {});
    TensorDesc x2_scale_desc;
    v4_node.GetInputDesc(4, x2_scale) {});

    if (x1_scale_desc.GetDataType() != DT_INVALID && x2_scale_desc.GetDataType() != DT_INVALID) {
        bool is_a8w8_gb_dtype = (x1_dtype == DT_INT8) && (x2_dtype == DT_INT8) &&
                                 (x1_scale_desc.GetDataType() == DT_FLOAT) &&
                                 (x2_scale_desc.GetDataType() == DT_FLOAT) &&
                                 (output_dtype == DT_BF16);

        Shape x1_shape = x1_desc.GetShape();
        Shape x2_shape = x2_desc.GetShape();
        Shape x1_scale_shape = x1_scale_desc.GetShape();
        Shape x2_scale_shape = x2_scale_desc.GetShape();

        bool is_a8w8_gb_dim = (x1_shape.GetDimNum() == x1_scale_shape.GetDimNum()) &&
                              (x2_shape.GetDimNum() == x2_scale_shape.GetDimNum());

        if (is_a8w8_gb_dtype && is_a8w8_gb_dim) {
            OPS_LOG_D(kPassName.c_str(), "No need for fusion in G-B quantification");
            return false;
        }
    }

    return true;
}

std::unique_ptr<Graph> QuantBatchMatmulV4ToV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for QuantBatchMatmulV4ToV3FusionPass");

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);

    NodeIo v4_node_io;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kCaptureTensorIdx, v4_node_io) != SUCCESS,
        nullptr, kPassName.c_str(), "Failed to get captured tensor.");

    auto v4_node = v4_node_io.node;

    auto replace_graph_builder = es::EsGraphBuilder("replacement");

    auto r_x1 = replace_graph_builder.CreateInput(0, "x1", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_x2 = replace_graph_builder.CreateInput(1, "x2", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_scale = replace_graph_builder.CreateInput(2, "scale", input_dtypes[4], input_formats[4], input_shapes[4].GetDims());
    auto r_offset = replace_graph_builder.CreateInput(3, "offset", input_dtypes[7], input_formats[7], input_shapes[7].GetDims());
    auto r_bias = replace_graph_builder.CreateInput(4, "bias", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());
    auto r_pertoken_scale = replace_graph_builder.CreateInput(5, "pertoken_scale", input_dtypes[3], input_formats[3], input_shapes[3].GetDims());

    auto quant_batch_matmul_v3 = es::QuantBatchMatmulV3(
        r_x1, r_x2, r_scale, r_offset, r_bias, r_pertoken_scale);

    GraphUniqPtr replace_graph = replace_graph_builder.BuildAndReset({quant_batch_matmul_v3});

    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    return replace_graph;
}

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraph_inputs, std::vector<Shape>& input_shapes,
    std::vector<DataType>& input_dtypes, std::vector<Format>& input_formats)
{
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
        input_dtypes.emplace_back(tensor_desc.GetDataType());
        input_formats.emplace_back(tensor_desc.GetFormat());
    }
}

static Status InferShape(
    const std::unique_ptr<Graph>& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

REG_FUSION_PASS(QuantBatchMatmulV4ToV3FusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops

/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include "common/inc/error_util.h"
#include "quant_batch_matmul_v4_to_v3_fusion_pass.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "QuantBatchMatmulV4ToV3FusionPass";
const int64_t kCaptureQmmV4Node = 0;

// V3 to V4 input index mapping
const std::map<size_t, int64_t> kV3ToV4IndexMap {
    {0, 0},  // V3[0] x1      -> V4[0] x1
    {1, 1},  // V3[1] x2      -> V4[1] x2
    {2, 4},  // V3[2] scale    -> V4[4] x2_scale
    {3, 7},  // V3[3] offset   -> V4[7] y_offset
    {4, 2},  // V3[4] bias     -> V4[2] bias
    {5, 3}   // V3[5] per_token_scale -> V4[3] x1_scale
};

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraph_inputs,
    std::vector<Shape>& input_shapes,
    std::vector<DataType>& input_dtypes,
    std::vector<Format>& input_formats)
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
    const GraphUniqPtr& replace_graph,
    const std::vector<SubgraphInput>& subgraph_inputs)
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

} // namespace

std::vector<PatternUniqPtr> QuantBatchMatmulV4ToV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    
    auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4ToV3Pattern");
    auto x1 = graph_builder.CreateInput(0, "x1");
    auto x2 = graph_builder.CreateInput(1, "x2");
    auto bias = graph_builder.CreateInput(2, "bias");
    auto x1_scale = graph_builder.CreateInput(3, "x1_scale");
    auto x2_scale = graph_builder.CreateInput(4, "x2_scale");
    auto y_scale = graph_builder.CreateInput(5, "y_scale");
    auto x1_offset = graph_builder.CreateInput(6, "x1_offset");
    auto x2_offset = graph_builder.CreateInput(7, "x2_offset");
    auto y_offset = graph_builder.CreateInput(8, "y_offset");
    auto x2_table = graph_builder.CreateInput(9, "x2_table");
    
    auto qmm_v4 = es::QuantBatchMatmulV4(x1, x2, bias, x1_scale, x2_scale, y_scale,
                                       x1_offset, x2_offset, y_offset, x2_table,
                                       DT_FLOAT16);
    
    auto graph = graph_builder.BuildAndReset({qmm_v4});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*qmm_v4.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));
    
    return patterns;
}

bool QuantBatchMatmulV4ToV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for QuantBatchMatmulV4ToV3FusionPass");
    
    NodeIo qmm_v4_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kCaptureQmmV4Node, qmm_v4_node) != SUCCESS, 
        false, kPassName.c_str(), "Get QuantBatchMatmulV4 node failed.");
    
    // Get input and output tensor descriptions
    TensorDesc x1_desc;
    TensorDesc x2_desc;
    TensorDesc x1_scale_desc;
    TensorDesc x2_scale_desc;
    TensorDesc output_desc;
    
    qmm_v4_node.node.GetInputDesc(0, x1_desc);   // x1
    qmm_v4_node.node.GetInputDesc(1, x2_desc);   // x2
    qmm_v4_node.node.GetInputDesc(3, x1_scale_desc); // x1_scale
    qmm_v4_node.node.GetInputDesc(4, x2_scale_desc); // x2_scale
    qmm_v4_node.node.GetOutputDesc(0, output_desc); // y
    
    // Check if V4 is supported (no need for fusion if already supported)
    bool is_v4_supported = (x1_desc.GetDataType() == ge::DT_FLOAT8_E4M3FN) &&
                          (x2_desc.GetDataType() == ge::DT_FLOAT4_E2M1 || x2_desc.GetDataType() == ge::DT_FLOAT) &&
                          (output_desc.GetDataType() == ge::DT_BF16 || output_desc.GetDataType() == ge::DT_FLOAT16);
    
    if (is_v4_supported) {
        OPS_LOG_D(kPassName.c_str(), "V4 is supported, no need for fusion");
        return false;
    }
    
    // Check G-B quantization case (no need for fusion)
    if (x1_scale_desc.GetDataType() != ge::DT_UNDEFINED && x2_scale_desc.GetDataType() != ge::DT_UNDEFINED) {
        bool is_a8w8_gb_dtype = (x1_desc.GetDataType() == ge::DT_INT8 && 
                                  x2_desc.GetDataType() == ge::DT_INT8 &&
                                  x1_scale_desc.GetDataType() == ge::DT_FLOAT && 
                                  x2_scale_desc.GetDataType() == ge::DT_FLOAT &&
                                  output_desc.GetDataType() == ge::DT_BF16);
        
        if (is_a8w8_gb_dtype) {
            auto x1_shape = x1_desc.GetOriginShape();
            auto x2_shape = x2_desc.GetOriginShape();
            auto x1_scale_shape = x1_scale_desc.GetOriginShape();
            auto x2_scale_shape = x2_scale_desc.GetOriginShape();
            
            // For G-B quantization, check if scale dimensions match input dimensions
            // Using GetDimNum() to compare dimension counts
            bool is_a8w8_gb_dim = (x1_shape.GetDimNum() == x1_scale_shape.GetDimNum()) &&
                                  (x2_shape.GetDimNum() == x2_scale_shape.GetDimNum());
            
            if (is_a8w8_gb_dim) {
                OPS_LOG_D(kPassName.c_str(), "G-B quantization detected, no need for fusion");
                return false;
            }
        }
    }
    
    return true;
}

GraphUniqPtr QuantBatchMatmulV4ToV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for QuantBatchMatmulV4ToV3FusionPass");
    
    // Get subgraph inputs
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    
    // Get input info
    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);
    
    // Get V4 node to copy attributes
    NodeIo qmm_v4_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kCaptureQQmmV4Node, qmm_v4_node) != SUCCESS, 
        nullptr, kPassName.c_str(), "Get QuantBatchMatmulV4 node failed.");
    
    // Get attributes from V4 node
    int64_t dtype = DT_FLOAT16;
    int64_t compute_type = -1;
    bool transpose_x1 = false;
    bool transpose_x2 = false;
    int64_t group_size = -1;
    
    qmm_v4_node.node.GetAttr("dtype", dtype);
    qmm_v4_node.node.GetAttr("compute_type", compute_type);
    qmm_v4_node.node.GetAttr("transpose_x1", transpose_x1);
    qmm_v4_node.node.GetAttr("transpose_x2", transpose_x2);
    qmm_v4_node.node.GetAttr("group_size", group_size);
    
    // Build replacement graph
    auto replace_graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4ToV3Replacement");
    
    // Map V4 inputs to V3 inputs
    // V3[0] x1      <- V4[0] x1
    // V3[1] x2      <- V4[1] x2
    // V3[2] scale    <- V4[4] x2_scale
    // V3[3] offset   <- V4[7] y_offset
    // V3[4] bias     <- V4[2] bias
    // V3[5] per_token_scale <- V4[3] x1_scale
    
    auto r_x1 = replace_graph_builder.CreateInput(
        0, "x1", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_x2 = replace_graph_builder.CreateInput(
        1, "x2", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_scale = replace_graph_builder.CreateInput(
        2, "scale", input_dtypes[4], input_formats[4], input_shapes[4].GetDims());
    auto r_offset = replace_graph_builder.CreateInput(
        3, "offset", input_dtypes[7], input_formats[7], input_shapes[7].GetDims());
    auto r_bias = replace_graph_builder.CreateInput(
        4, "bias", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());
    auto r_pertoken_scale = replace_graph_builder.CreateInput(
        5, "pertoken_scale", input_dtypes[3], input_formats[3], input_shapes[3].GetDims());
    
    // Create QuantBatchMatmulV3 node
    auto qmm_v3 = es::QuantBatchMatmulV3(r_x1, r_x2, r_scale, r_offset, r_bias, r_pertoken_scale, 
                                         dtype, transpose_x1, transpose_x2, group_size);
    
    // Build replacement graph
    GraphUniqPtr replace_graph = replace_graph_builder.BuildAndReset({qmm_v3});
    
    // Infer shape
    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }
    
    return replace_graph;
}

REG_FUSION_PASS(QuantBatchMatmulV4ToV3FusionPass).Stage(CustomPassStage::kAfterInferShape);
} // namespace ops

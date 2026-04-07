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
#include "softmax_grad_ext_fusion_pass.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "SoftmaxGradExtFusionPass";
const std::string kPassNameV2 = "SoftmaxGradExtV2FusionPass";
const std::string kPatternMul = "mul";
const std::string kPatternMul1 = "mul1";
const std::string kPatternMulGrad = "mulGrad";
const std::string kPatternSum = "sum";
const std::string kPatternSub = "sub";
const std::string kPatternInput0 = "Input0";
const std::string kPatternInput1 = "Input1";
const std::string kPatternInput2 = "Input2";
const std::string kOpTypeMul = "Mul";
const std::string kOpTypeReduceSum = "ReduceSum";
const std::string kOpTypeReduceSumD = "ReduceSumD";
const std::string kOpTypeSub = "Sub";
const std::string kOpTypeSoftmaxGradExt = "SoftmaxGradExt";
const std::string kAttrAxis = "axes";
const std::string kAttrKeepDims = "keep_dims";

bool IsUnknownShape(const std::vector<int64_t>& dims)
{
    for (auto dim : dims) {
        if (dim == -1) {
            return true;
        }
    }
    return false;
}

// Create pattern for SoftmaxGradExtFusionPass
PatternUniqPtr MakePatternSoftmaxGradExt()
{
    std::string pattern_name = "SoftmaxGradExtFusionPass";
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());
    auto input0 = graph_builder.CreateInput(0, "input0");
    auto input1 = graph_builder.CreateInput(1, "input1");
    auto input2 = graph_builder.CreateInput(2, "input2");

    // Build pattern using CompliantNodeBuilder
    auto mul = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto sum = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"axes", CompliantNodeBuilder::kEsIrAttrRequired, ""},
            {"keep_dims", CompliantNodeBuilder::kEsIrAttrRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto sub = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto mul1 = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto mulGrad = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},

    mul.SetInputs({{"x", input0.GetProducer()}, {"y", input1.GetProducer()}});
    sum.SetInputs({{"x", mul.GetOutput(0).GetProducer()}});
    sub.SetInputs({{"x", input0.GetProducer()}, {"y", sum.GetOutput(0).GetProducer()}});
    mul1.SetInputs({{"x", input2.GetProducer()}, {"y", input1.GetProducer()}});
    mulGrad.SetInputs({{"x", mul1.GetOutput(0).GetProducer()}, {"y", sub.GetOutput(0).GetProducer()});

    auto graph = graph_builder.BuildAndReset({mulGrad.GetOutput(0)});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*mul.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*mul1.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*mulGrad.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*sum.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*sub.GetOutput(0).GetProducer(), 0});
    return pattern;
}

// Create patterns for SoftmaxGradExtV2FusionPass (4 variants)
PatternUniqPtr MakePatternSoftmaxGradExtV2(int variant)
{
    std::string pattern_name = "SoftmaxGradExtV2FusionPass_" + std::to_string(variant);
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());
    auto input0 = graph_builder.CreateInput(0, "input0");
    auto input1 = graph_builder.CreateInput(1, "input1");
    auto input2 = graph_builder.CreateInput(2, "input2");

    // Build pattern using CompliantNodeBuilder
    auto mul = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto sum = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"axes", CompliantNodeBuilder::kEsIrAttrRequired, ""},
            {"keep_dims", CompliantNodeBuilder::kEsIrAttrRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto sub = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto mul1 = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    auto mulGrad = CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},

    mul.SetInputs({{"x", input0.GetProducer()}, {"y", input1.GetProducer()}});
    sum.SetInputs({{"x", mul.GetOutput(0).GetProducer()}});
    sub.SetInputs({{"x", input0.GetProducer()}, {"y", sum.GetOutput(0).GetProducer()});

    // 4 variants based on input order to mul1 and mulGrad
    switch (variant) {
        case 0:
            mul1.SetInputs({{"x", input1.GetProducer()}, {"y", sub.GetOutput(0).GetProducer()});
            mulGrad.SetInputs({{"x", mul1.GetOutput(0).GetProducer()}, {"y", input2.GetProducer()}});
            break;
        case 1:
            mul1.SetInputs({{"x", sub.GetOutput(0).GetProducer()}, {"y", input1.GetProducer()});
            mulGrad.SetInputs({{"x", mul1.GetOutput(0).GetProducer()}, {"y", input2.GetProducer()}});
            break;
        case 2:
            mul1.SetInputs({{"x", input1.GetProducer()}, {"y", sub.GetOutput(0).GetProducer()});
            mulGrad.SetInputs({{"x", input2.GetProducer()}, {"y", mul1.GetOutput(0).GetProducer()});
            break;
        case 3:
            mul1.SetInputs({{"x", sub.GetOutput(0).GetProducer()}, {"y", input1.GetProducer()});
            mulGrad.SetInputs({{"x", input2.GetProducer()}, {"y", mul1.GetOutput(0).GetProducer()});
            break;
    }

    auto graph = graph_builder.BuildAndReset({mulGrad.GetOutput(0)});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*mul.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*mul1.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*mulGrad.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*sum.GetOutput(0).GetProducer(), 0})
        .CaptureTensor({*sub.GetOutput(0).GetProducer(), 0});
    return pattern;
}

bool CheckInputsValid(const std::unique_ptr<MatchResult>& match_result)
{
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    for (const auto& input : subgraph_inputs) {
        TensorDesc tensor_desc;
        input.node.GetOutputDesc(0, tensor_desc);
        Shape shape = tensor_desc.GetShape();
        if (IsUnknownShape(shape.GetDims())) {
            OPS_LOG_D(kPassName.c_str(), "Input has unknown shape, skip fusion.");
            return false;
        }
    }
    return true;
}

} // namespace

// SoftmaxGradExtFusionPass implementation
std::vector<PatternUniqPtr> SoftmaxGradExtFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    patterns.emplace_back(MakePatternSoftmaxGradExt());
    return patterns;
}

bool SoftmaxGradExtFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for SoftmaxGradExtFusionPass");

    if (!CheckInputsValid(match_result)) {
        return false;
    }

    return true;
}

std::unique_ptr<Graph> SoftmaxGradExtFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for SoftmaxGradExtFusionPass");

    // Get captured nodes
    NodeIo sum_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(3, sum_node) != SUCCESS, nullptr, kPassName.c_str(),
        "Failed to get sum node.");

    // Get axis and keep_dims attributes from ReduceSum node
    std::vector<int32_t> axis;
    bool keep_dims = true;

    // Try to get axis attribute (might be int or list depending on version)
    int32_t axis_value;
    if (sum_node.node.GetAttr(kAttrAxis, axis_value) == SUCCESS) {
        axis.push_back(axis_value);
    } else if (sum_node.node.GetAttr(kAttrAxis, axis) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get axis attribute.");
        return nullptr;
    }

    if (sum_node.node.GetAttr(kAttrKeepDims, keep_dims) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get keep_dims attribute.");
        return nullptr;
    }

    // Get input information
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);

    // Build replacement graph using CompliantNodeBuilder
    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto r_input0 = replace_graph_builder.CreateInput(
        0, "input0", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_input1 = replace_graph_builder.CreateInput(
        1, "input1", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_input2 = replace_graph_builder.CreateInput(
        2, "input2", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());

    // Create SoftmaxGradExt node using CompliantNodeBuilder
    auto softmax_grad_ext = CompliantNodeBuilder(replace_graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},

    softmax_grad_ext.SetInputs({{"x", r_input0.GetProducer()}, {"y", r_input1.GetProducer()}, {"z", r_input2.GetProducer()}});

    // Set attributes
    if (axis.size() == 1) {
        softmax_grad_ext.SetAttr(kAttrAxis, axis[0]);
    } else {
        softmax_grad_ext.Set.SetAttr(kAttrAxis, axis);
    }
    softmax_grad_ext.SetAttr(kAttrKeepDims, keep_dims);

    // Set output desc
    TensorDesc output_desc;
    output_desc.SetDataType(input_dtypes[0]);
    output_desc.SetFormat(input_formats[0]);
    output_desc.SetShape(input_shapes[0]);
    softmax_grad_ext.AddOutputDesc(output_desc);

    es::EsTensorHolder output(softmax_grad_ext.GetOutput(0), 0);

    std::unique_ptr<Graph> replace_graph = replace_graph_builder.BuildAndReset({output});
    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    return replace_graph;
}

// SoftmaxGradExtV2FusionPass implementation
std::vector<PatternUniqPtr> SoftmaxGradExtV2FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    for (int i = 0; i < 4; ++i) {
        patterns.emplace_back(MakePatternSoftmaxGradExtV2(i));
    }
    return patterns;
}

bool SoftmaxGradExtV2FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassNameV2.c_str(), "Enter MeetRequirements for SoftmaxGradExtV2FusionPass");

    if (!CheckInputsValid(match_result)) {
        return false;
    }

    return true;
}

std::unique_ptr<Graph> SoftmaxGradExtV2FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassNameV2.c_str(), "Enter Replacement for SoftmaxGradExtV2FusionPass");

    // Get captured nodes
    NodeIo sum_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(3, sum_node) != SUCCESS, nullptr, kPassNameV2.c_str(),
        "Failed to get sum node.");

    // Get axis and keep_dims attributes from ReduceSum node
    std::vector<int32_t> axis;
    bool keep_dims = true;

    // Try to get axis attribute (might be int or list depending on version)
    int32_t axis_value;
    if (sum_node.node.GetAttr(kAttrAxis, axis_value) == SUCCESS) {
        axis.push_back(axis_value);
    } else if (sum_node.node.GetAttr(kAttrAxis, axis) != SUCCESS) {
        OPS_LOG_E(kPassNameV2.c_str(), "Failed to get axis attribute.");
        return nullptr;
    }

    if (sum_node.node.GetAttr(kAttrKeepDims, keep_dims) != SUCCESS) {
        OPS_LOG_E(kPassNameV2.c_str(), "Failed to get keep_dims attribute.");
        return nullptr;
    }

    // Get input information
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);

    // Build replacement graph using CompliantNodeBuilder
    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto r_input0 = replace_graph_builder.CreateInput(
        0, "input0", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_input1 = replace_graph_builder.CreateInput(
        1, "input1", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_input2 = replace_graph_builder.CreateInput(
        2, "input2", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());

    // Create SoftmaxGradExt node using CompliantNodeBuilder
    auto softmax_grad_ext = CompliantNodeBuilder(replace_graph_builder.GetCGraphBuilder())
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"y", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"z", CompliantNodeBuilder::kEsIrOutputRequired, ""},

    softmax_grad_ext.SetInputs({{"x", r_input0.GetProducer()}, {"y", r_input1.GetProducer()}, {"z", r_input2.GetProducer()}});

    // Set attributes
    if (axis.size() == 1) {
        softmax_grad_ext.SetAttr(kAttrAxis, axis[0]);
    } else {
        softmax_grad_ext.SetAttr(kAttrAxis, axis);
    }
    softmax_grad_ext.SetAttr(kAttrKeepDims, keep_dims);

    // Set output desc
    TensorDesc output_desc;
    output_desc.SetDataType(input_dtypes[0]);
    output_desc.SetFormat(input_formats[0]);
    output_desc.SetShape(input_shapes[0]);
    softmax_grad_ext.AddOutputDesc(output_desc);

    es::EsTensorHolder output(softmax_grad_ext.GetOutput(0), 0);

    std::unique_ptr<Graph> replace_graph = replace_graph_builder.BuildAndReset({output});
    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(kPassNameV2.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    return replace_graph;
}

REG_FUSION_PASS(SoftmaxGradExtFusionPass).Stage(CustomPassStage::kAfterInferShape);
REG_FUSION_PASS(SoftmaxGradExtV2FusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops

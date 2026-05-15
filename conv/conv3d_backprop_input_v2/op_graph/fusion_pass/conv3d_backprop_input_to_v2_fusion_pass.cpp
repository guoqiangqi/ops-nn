/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_input_to_v2_fusion_pass.h"

#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "log/log.h"
#include "ge/ge_utils.h"
#include "ge/compliant_node_builder.h"
#include "graph/utils/type_utils.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;

std::vector<PatternUniqPtr> Conv3DBackpropInputToV2FusionPass::Patterns()
{
    OP_LOGD(kPassName.c_str(), "Enter Patterns for Conv3DBackpropInputToV2FusionPass");
    std::vector<PatternUniqPtr> patterns;
    
    // Build pattern using CompliantNodeBuilder since Conv3DBackpropInput has no ES API
    auto graphBuilder = es::EsGraphBuilder(kPassName.c_str());
    
    // Get Graph pointer for CompliantNodeBuilder
    auto *graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    
    // Create placeholder graph with CompliantNodeBuilder
    auto node = es::CompliantNodeBuilder(graph)
        .OpType(kConv3DBackpropInput.c_str())
        .Name("conv3d_backprop_input_pattern")
        .IrDefInputs({
            {"input_size", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .IrDefAttrs({
            {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
            {"pads", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
            {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
            {"groups", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", AttrValue()},
            {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()},
        })
        .InstanceOutputDataType("y", DT_FLOAT16)
        .InstanceOutputShape("y", {256, 1, 8, 8, 512})
        .InstanceOutputFormat("y", FORMAT_NDHWC)
        .Build();
    
    // Get output tensor holder from node
    auto *yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    es::EsTensorHolder yTensor(yHolder);
    
    auto graphPtr = graphBuilder.BuildAndReset({yTensor});
    auto pattern = std::make_unique<Pattern>(std::move(*graphPtr));
    pattern->CaptureTensor({*yTensor.GetProducer(), 0});
    
    patterns.emplace_back(std::move(pattern));
    
    OP_LOGD(kPassName.c_str(), "End Patterns for Conv3DBackpropInputToV2FusionPass");
    return patterns;
} 

bool Conv3DBackpropInputToV2FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OP_LOGD(kPassName.c_str(), "Enter MeetRequirements for Conv3DBackpropInputToV2FusionPass");
    
    // Get matched node
    NodeIo nodeIo;
    if (matchResult->GetCapturedTensor(0, nodeIo) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to get captured tensor.");
        return false;
    }
    
    GNode node = nodeIo.node;
    
    // Check node type
    AscendString nodeType;
    if (node.GetType(nodeType) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get node type.");
        return false;
    }
    
    if (nodeType.GetString() != kConv3DBackpropInput) {
        OP_LOGD(kPassName.c_str(), "Node type is not Conv3DBackpropInput, type is %s.", nodeType.GetString());
        return false;
    }
    
    // Check platform support
    if (!CheckPlatformSupport()) {
        OP_LOGD(kPassName.c_str(), "Platform not supported.");
        return false;
    }
    
    // Check dtype support
    if (!CheckDtypeSupport(node)) {
        OP_LOGD(kPassName.c_str(), "Dtype not supported.");
        return false;
    }
    
    OP_LOGD(kPassName.c_str(), "MeetRequirements check passed.");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckPlatformSupport()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
            platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Get platform info failed.");
        return false;
    }
    
    // Check if platform supports Intrinsic_data_move_out2l1_dn2nz (Ascend950)
    bool supportOut2L1Dn2Nz = platformInfo.ai_core_intrinsic_dtype_map.find(
        "Intrinsic_data_move_out2l1_dn2nz") != platformInfo.ai_core_intrinsic_dtype_map.end();
    
    if (!supportOut2L1Dn2Nz) {
        OP_LOGD(kPassName.c_str(), "Platform does not support Intrinsic_data_move_out2l1_dn2nz.");
        return false;
    }
    
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckDtypeSupport(const GNode& node)
{
    // Check filter dtype
    TensorDesc filterDesc;
    if (node.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get filter desc.");
        return false;
    }
    
    DataType filterDtype = filterDesc.GetDataType();
    if (Conv3ddx_Input_Dtype_Map.find(filterDtype) == Conv3ddx_Input_Dtype_Map.end()) {
        OP_LOGD(kPassName.c_str(), "Filter dtype %s not supported.",
                ge::TypeUtils::DataTypeToSerialString(filterDtype).c_str());
        return false;
    }
    
    // Check out_backprop dtype
    TensorDesc outBackpropDesc;
    if (node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get out_backprop desc.");
        return false;
    }
    
    DataType outBackpropDtype = outBackpropDesc.GetDataType();
    if (Conv3ddx_Input_Dtype_Map.find(outBackpropDtype) == Conv3ddx_Input_Dtype_Map.end()) {
        OP_LOGD(kPassName.c_str(), "Out_backprop dtype %s not supported.",
                ge::TypeUtils::DataTypeToSerialString(outBackpropDtype).c_str());
        return false;
    }
    
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    // Reset isDynamic flag
    isDynamic = false;
    
    // Get filter format
    TensorDesc filterDesc;
    if (node.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get filter desc.");
        return false;
    }
    
    Format filterFormat = filterDesc.GetOriginFormat();
    if (filterFormat != FORMAT_DHWCN) {
        OP_LOGD(kPassName.c_str(), "Filter format is not DHWCN, no transpose needed.");
        return false;
    }
    
    // Check dynamic shape
    Shape filterShape = filterDesc.GetShape();
    isDynamic = (filterShape.GetShapeSize() == -1);
    
    // Get out_backprop format
    TensorDesc outBackpropDesc;
    if (node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get out_backprop desc.");
        return false;
    }
    
    Format outBackpropFormat = outBackpropDesc.GetOriginFormat();
    if (outBackpropFormat != FORMAT_NDHWC) {
        OP_LOGD(kPassName.c_str(), "Out_backprop format is not NDHWC, no transpose needed.");
        return false;
    }
    
    Shape outBackpropShape = outBackpropDesc.GetShape();
    isDynamic = isDynamic || (outBackpropShape.GetShapeSize() == -1);
    
    // Get shape
    std::vector<int64_t> outBackpropShapeVec = outBackpropShape.GetDims();
    if (outBackpropShapeVec.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(kPassName.c_str(), "Out_backprop shape size is not 5.");
        return false;
    }
    
    // Get strides and dilations
    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    if (!node.GetAttr("strides", strides) || strides.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(kPassName.c_str(), "Failed to get strides or size mismatch.");
        return false;
    }
    
    if (!node.GetAttr("dilations", dilations) || dilations.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(kPassName.c_str(), "Failed to get dilations or size mismatch.");
        return false;
    }
    
    // Check stride_h = 2 and stride_w = 2
    if (strides[H_DIM_NDHWC_INDEX] != 2 || strides[W_DIM_NDHWC_INDEX] != 2) {
        OP_LOGD(kPassName.c_str(), "Stride h or w is not 2.");
        return false;
    }
    
    // Check dilation_h = 1 and dilation_w = 1
    if (dilations[H_DIM_NDHWC_INDEX] != 1 || dilations[W_DIM_NDHWC_INDEX] != 1) {
        OP_LOGD(kPassName.c_str(), "Dilation h or w is not 1.");
        return false;
    }
    
    // Check groups
    int64_t groups = 0;
    if (!node.GetAttr("groups", groups) || groups != 1) {
        OP_LOGD(kPassName.c_str(), "Groups is not 1.");
        return false;
    }
    
    // Check output shape
    TensorDesc outputDesc;
    if (node.GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get output desc.");
        return false;
    }
    
    Shape outputShape = outputDesc.GetShape();
    isDynamic = isDynamic || (outputShape.GetShapeSize() == -1);
    std::vector<int64_t> outputShapeVec = outputShape.GetDims();
    std::vector<int64_t> filterShapeVec = filterShape.GetDims();
    
    if (outputShapeVec.size() != CONV3D_DIM_LENGTH || filterShapeVec.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(kPassName.c_str(), "Output or filter shape size is not 5.");
        return false;
    }
    
    if (isDynamic) {
        OP_LOGD(kPassName.c_str(), "Dynamic shape, no transpose needed.");
        return false;
    }
    
    // Check shape whitelist
    if (!CheckShapeWhitelist(outputShapeVec, filterShapeVec, outBackpropShapeVec)) {
        OP_LOGD(kPassName.c_str(), "Shape not in whitelist.");
        return false;
    }
    
    OP_LOGD(kPassName.c_str(), "Transpose needed for this node.");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckShapeWhitelist(
    const std::vector<int64_t>& outputShape,
    const std::vector<int64_t>& filterShape,
    const std::vector<int64_t>& dedyShape)
{
    // Check output shape
    bool outputMatch = false;
    for (const auto& whitelistShape : kOutputShapeWhitelist) {
        if (outputShape == whitelistShape) {
            outputMatch = true;
            break;
        }
    }
    
    // Check filter shape
    bool filterMatch = false;
    for (const auto& whitelistShape : kFilterShapeWhitelist) {
        if (filterShape == whitelistShape) {
            filterMatch = true;
            break;
        }
    }
    
    // Check dedy shape
    bool dedyMatch = false;
    for (const auto& whitelistShape : kDedyShapeWhitelist) {
        if (dedyShape == whitelistShape) {
            dedyMatch = true;
            break;
        }
    }
    
    OP_LOGD(kPassName.c_str(), "Shape whitelist check: output_match=%d, filter_match=%d, dedy_match=%d",
            outputMatch, filterMatch, dedyMatch);
    
    return outputMatch && filterMatch && dedyMatch;
}

bool Conv3DBackpropInputToV2FusionPass::GetNodeAttrs(
    const GNode& node,
    std::vector<int64_t>& strides,
    std::vector<int64_t>& pads,
    std::vector<int64_t>& dilations,
    int64_t& groups,
    std::string& dataFormat,
    int64_t& opImplModeEnum)
{
    if (!node.GetAttr("strides", strides)) {
        OP_LOGE(kPassName.c_str(), "Failed to get strides.");
        return false;
    }
    
    if (!node.GetAttr("pads", pads)) {
        OP_LOGE(kPassName.c_str(), "Failed to get pads.");
        return false;
    }
    
    if (!node.GetAttr("dilations", dilations)) {
        OP_LOGE(kPassName.c_str(), "Failed to get dilations.");
        return false;
    }
    
    if (!node.GetAttr("groups", groups)) {
        OP_LOGE(kPassName.c_str(), "Failed to get groups.");
        return false;
    }
    
    AscendString dataFormatAscend;
    if (node.GetAttr("data_format", dataFormatAscend) != GRAPH_SUCCESS) {
        dataFormat = "NDHWC";
    } else {
        dataFormat = dataFormatAscend.GetString();
    }
    
    node.GetAttr("_op_impl_mode_enum", opImplModeEnum);
    
    return true;
}

es::EsTensorHolder Conv3DBackpropInputToV2FusionPass::CreateTransposeNode(
    es::EsGraphBuilder& builder,
    const es::EsTensorHolder& input,
    const std::vector<int32_t>& perm,
    const std::string& nodeName)
{
    auto *graph = builder.GetCGraphBuilder()->GetGraph();
    
    auto node = es::CompliantNodeBuilder(graph)
        .OpType("Transpose")
        .Name(nodeName.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"perm", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .Build();
    
    // Add edge from input to Transpose node
    es::AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    
    // Create perm const node and connect
    auto permNode = builder.CreateVector(perm);
    es::AddEdgeAndUpdatePeerDesc(*graph, *permNode.GetProducer(), permNode.GetProducerOutIndex(), node, 1);
    
    // Get output tensor holder
    auto *yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return es::EsTensorHolder(yHolder);
}

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(
    const std::unique_ptr<MatchResult>& matchResult)
{
    OP_LOGD(kPassName.c_str(), "Enter Replacement for Conv3DBackpropInputToV2FusionPass");
    
    // Get matched node
    NodeIo nodeIo;
    if (matchResult->GetCapturedTensor(0, nodeIo) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to get captured tensor in Replacement.");
        return nullptr;
    }
    
    GNode node = nodeIo.node;
    
    // Get attributes
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = 1;
    std::string dataFormat;
    int64_t opImplModeEnum = 0;
    
    if (!GetNodeAttrs(node, strides, pads, dilations, groups, dataFormat, opImplModeEnum)) {
        OP_LOGE(kPassName.c_str(), "Failed to get node attributes.");
        return nullptr;
    }
    
    // Check if need transpose
    bool needTranspose = CheckTransposeNeeded(node);
    OP_LOGD(kPassName.c_str(), "Need transpose: %d", needTranspose);
    
    // Build replacement graph
    std::string builderName = kPassName + "_replacement";
    auto replaceGraphBuilder = es::EsGraphBuilder(builderName.c_str());
    
    // Create inputs
    auto inputSizeInput = replaceGraphBuilder.CreateInput(INPUT_SIZE_INDEX);
    auto filterInput = replaceGraphBuilder.CreateInput(FILTER_INDEX);
    auto outBackpropInput = replaceGraphBuilder.CreateInput(OUT_BACKPROP_INDEX);
    
    // Prepare final inputs for Conv3DBackpropInputV2
    es::EsTensorHolder finalFilter = filterInput;
    es::EsTensorHolder finalOutBackprop = outBackpropInput;
    std::vector<int64_t> finalStrides = strides;
    std::vector<int64_t> finalDilations = dilations;
    std::string finalDataFormat = dataFormat;
    
    // Create transpose nodes if needed
    if (needTranspose) {
        OP_LOGD(kPassName.c_str(), "Creating transpose nodes.");
        
        // Filter transpose: DHWCN -> NCDHW
        auto filterTranspose = CreateTransposeNode(replaceGraphBuilder, filterInput, 
            FILTER_TRANSPOSE_PERM, builderName + "_filter_transpose");
        finalFilter = filterTranspose;
        
        // Out_backprop transpose: NDHWC -> NCDHW
        auto outBackpropTranspose = CreateTransposeNode(replaceGraphBuilder, outBackpropInput, 
            DEDY_TRANSPOSE_PERM, builderName + "_dedy_transpose");
        finalOutBackprop = outBackpropTranspose;
        
        // Adjust strides and dilations: NDHWC -> NCDHW
        if (finalStrides.size() == CONV3D_DIM_LENGTH) {
            std::rotate(finalStrides.begin() + 1, finalStrides.begin() + 4, finalStrides.end());
        }
        if (finalDilations.size() == CONV3D_DIM_LENGTH) {
            std::rotate(finalDilations.begin() + 1, finalDilations.begin() + 4, finalDilations.end());
        }
        
        finalDataFormat = "NCDHW";
    }
    
    // Calculate enable_hf32
    TensorDesc outBackpropDesc;
    node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDesc);
    DataType outBackpropDtype = outBackpropDesc.GetDataType();
    bool isFloat32 = outBackpropDtype == DataType::DT_FLOAT;
    bool isHf32OpImplMode = opImplModeEnum == HF32_PRECISION_MODE_INT;
    bool enableHf32 = isFloat32 && isHf32OpImplMode;
    
    OP_LOGD(kPassName.c_str(), "Set enable_hf32=%d for Conv3DBackpropInputV2.", enableHf32);
    
    // Create Conv3DBackpropInputV2
    auto conv3dBpInputV2 = es::Conv3DBackpropInputV2(
        inputSizeInput, finalFilter, finalOutBackprop,
        finalStrides, pads, finalDilations, groups, finalDataFormat.c_str(), enableHf32);
    
// Create output transpose if needed: NCDHW -> NDHWC
    es::EsTensorHolder finalOutput = conv3dBpInputV2;
    if (needTranspose) {
        finalOutput = CreateTransposeNode(replaceGraphBuilder, conv3dBpInputV2, 
            OUTPUT_TRANSPOSE_PERM, builderName + "_output_transpose");
    }
    
    // Build graph
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({finalOutput});
    
    if (replaceGraph == nullptr) {
        OP_LOGE(kPassName.c_str(), "Failed to build replacement graph.");
        return nullptr;
    }
    
    // Infer shape
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    
    if (GeUtils::InferShape(*replaceGraph, inputShapes) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "InferShape failed for replacement graph.");
        return nullptr;
    }
    
    // Update output desc
    GNode outputNode = *finalOutput.GetProducer();
    TensorDesc outputDesc;
    node.GetOutputDesc(OUTPUT_INDEX, outputDesc);
    outputNode.UpdateOutputDesc(OUTPUT_INDEX, outputDesc);
    
    // Set _op_impl_mode_enum attribute
    if (outputNode.SetAttr("_op_impl_mode_enum", opImplModeEnum) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to set _op_impl_mode_enum, but continue.");
    }
    
    OP_LOGD(kPassName.c_str(), "Replacement completed successfully.");
    return replaceGraph;
}

// Register fusion pass
REG_FUSION_PASS(Conv3DBackpropInputToV2FusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
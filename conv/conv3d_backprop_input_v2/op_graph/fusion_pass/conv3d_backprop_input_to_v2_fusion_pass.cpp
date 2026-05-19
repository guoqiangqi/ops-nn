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
using namespace Conv3DBackpropInputToV2;

bool Conv3DBackpropInputToV2FusionPass::MeetRequirements(const GNode &convBpInputNode)
{
    // Log node info for matching trace
    AscendString nodeName;
    convBpInputNode.GetName(nodeName);
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
            "[MATCH TRACE] DecomposePass matched Conv3DBackpropInput node: %s", nodeName.GetString());
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Enter MeetRequirements for Conv3DBackpropInputToV2FusionPass");
    
    // Check platform support - only Ascend950 is supported
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
            platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Get platform info failed.");
        return false;
    }
    
    // Check SOC version
    const std::string socVersion = platformInfo.str_info.short_soc_version;
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Current SOC version: %s", socVersion.c_str());
    
    if (SUPPORT_SOC_LIST.find(socVersion) == SUPPORT_SOC_LIST.end()) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
                "Conv3DBackpropInputToV2FusionPass only support soc version Ascend950.");
        return false;
    }
    
    // Check intrinsic support (Ascend950 specific)
    bool supportOut2L1Dn2Nz = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") !=
                              platformInfo.ai_core_intrinsic_dtype_map.end();
    if (!supportOut2L1Dn2Nz) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
                "Platform does not support Intrinsic_data_move_out2l1_dn2nz.");
        return false;
    }
    
    npuArch = SUPPORT_SOC_LIST.at(socVersion);
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Platform check passed for SOC: %s", socVersion.c_str());
    
    // Check dtype support - filter and out_backprop must be supported
    TensorDesc filterDesc;
    if (convBpInputNode.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get filter desc.");
        return false;
    }
    
    DataType filterDtype = filterDesc.GetDataType();
    TensorDesc outBackpropDesc;
    if (convBpInputNode.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDesc) != GRAPH_SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get out_backprop desc.");
        return false;
    }
    
    DataType outBackpropDtype = outBackpropDesc.GetDataType();
    TensorDesc outputDesc;
    if (convBpInputNode.GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get output desc.");
        return false;
    }
    
    DataType outputDtype = outputDesc.GetDataType();
    
    // Check dtype combination
    std::vector<DataType> dtypeCombination = {filterDtype, outBackpropDtype, outputDtype};
    bool dtypeSupported = false;
    for (const auto &supportedDtypes : CONV_BP_INPUT_SUPPORT_DTYPES) {
        if (dtypeCombination == supportedDtypes) {
            dtypeSupported = true;
            break;
        }
    }
    
    if (!dtypeSupported) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
                "Dtype combination not supported: filter=%s, out_backprop=%s, output=%s.",
                ge::TypeUtils::DataTypeToSerialString(filterDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(outBackpropDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(outputDtype).c_str());
        return false;
    }
    
    // Note: Dynamic shape is supported for fusion, but transpose nodes won't be inserted
    // This matches the original Conv3DBackpropInputToV2FusionPass logic
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "MeetRequirements check passed.");
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
            "[MATCH SUCCESS] Node %s will be fused to Conv3DBackpropInputV2", nodeName.GetString());
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded(const GNode &node)
{
    // Reset isDynamic flag
    isDynamic = false;
    
    // Get filter format
    TensorDesc filterDesc;
    if (node.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get filter desc.");
        return false;
    }
    
    Format filterFormat = filterDesc.GetOriginFormat();
    if (filterFormat != FORMAT_DHWCN) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Filter format is not DHWCN, no transpose needed.");
        return false;
    }
    
    // Check dynamic shape
    Shape filterShape = filterDesc.GetShape();
    isDynamic = (filterShape.GetShapeSize() == -1);
    
    // Get out_backprop format
    TensorDesc outBackpropDesc;
    if (node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDesc) != GRAPH_SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get out_backprop desc.");
        return false;
    }
    
    Format outBackpropFormat = outBackpropDesc.GetOriginFormat();
    if (outBackpropFormat != FORMAT_NDHWC) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Out_backprop format is not NDHWC, no transpose needed.");
        return false;
    }
    
    Shape outBackpropShape = outBackpropDesc.GetShape();
    isDynamic = isDynamic || (outBackpropShape.GetShapeSize() == -1);
    
    // Get shape
    std::vector<int64_t> outBackpropShapeVec = outBackpropShape.GetDims();
    if (outBackpropShapeVec.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Out_backprop shape size is not 5.");
        return false;
    }
    
    // Get strides and dilations
    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    if (!node.GetAttr("strides", strides) || strides.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get strides or size mismatch.");
        return false;
    }
    
    if (!node.GetAttr("dilations", dilations) || dilations.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get dilations or size mismatch.");
        return false;
    }
    
    // Check stride_h = 2 and stride_w = 2
    if (strides[H_DIM_NDHWC_INDEX] != 2 || strides[W_DIM_NDHWC_INDEX] != 2) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Stride h or w is not 2.");
        return false;
    }
    
    // Check dilation_h = 1 and dilation_w = 1
    if (dilations[H_DIM_NDHWC_INDEX] != 1 || dilations[W_DIM_NDHWC_INDEX] != 1) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Dilation h or w is not 1.");
        return false;
    }
    
    // Check groups
    int64_t groups = 0;
    if (!node.GetAttr("groups", groups) || groups != 1) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Groups is not 1.");
        return false;
    }
    
    // Check output shape
    TensorDesc outputDesc;
    if (node.GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get output desc.");
        return false;
    }
    
    Shape outputShape = outputDesc.GetShape();
    isDynamic = isDynamic || (outputShape.GetShapeSize() == -1);
    std::vector<int64_t> outputShapeVec = outputShape.GetDims();
    std::vector<int64_t> filterShapeVec = filterShape.GetDims();
    
    if (outputShapeVec.size() != CONV3D_DIM_LENGTH || filterShapeVec.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Output or filter shape size is not 5.");
        return false;
    }
    
    if (isDynamic) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Dynamic shape, no transpose needed.");
        return false;
    }
    
    // Check shape whitelist
    if (!CheckShapeWhitelist(outputShapeVec, filterShapeVec, outBackpropShapeVec)) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Shape not in whitelist.");
        return false;
    }
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose needed for this node.");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckShapeWhitelist(
    const std::vector<int64_t> &outputShape,
    const std::vector<int64_t> &filterShape,
    const std::vector<int64_t> &dedyShape)
{
    // Check output shape
    bool outputMatch = false;
    for (const auto &whitelistShape : OUTPUT_SHAPE_WHITELIST) {
        if (outputShape == whitelistShape) {
            outputMatch = true;
            break;
        }
    }
    
    // Check filter shape
    bool filterMatch = false;
    for (const auto &whitelistShape : FILTER_SHAPE_WHITELIST) {
        if (filterShape == whitelistShape) {
            filterMatch = true;
            break;
        }
    }
    
    // Check dedy shape
    bool dedyMatch = false;
    for (const auto &whitelistShape : DEDY_SHAPE_WHITELIST) {
        if (dedyShape == whitelistShape) {
            dedyMatch = true;
            break;
        }
    }
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
            "Shape whitelist check: outputMatch=%d, filterMatch=%d, dedyMatch=%d",
            outputMatch, filterMatch, dedyMatch);
    
    return outputMatch && filterMatch && dedyMatch;
}

bool Conv3DBackpropInputToV2FusionPass::GetNodeAttrs(
    const GNode &node,
    std::vector<int64_t> &strides,
    std::vector<int64_t> &pads,
    std::vector<int64_t> &dilations,
    int64_t &groups,
    std::string &dataFormat,
    int64_t &opImplModeEnum)
{
    AscendString nodeName;
    node.GetName(nodeName);
    
    if (node.GetAttr("strides", strides) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Get strides from %s failed.", nodeName.GetString());
        return false;
    }
    
    if (node.GetAttr("pads", pads) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Get pads from %s failed.", nodeName.GetString());
        return false;
    }
    
    if (node.GetAttr("dilations", dilations) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Get dilations from %s failed.", nodeName.GetString());
        return false;
    }
    
    if (node.GetAttr("groups", groups) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Get groups from %s failed.", nodeName.GetString());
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

EsTensorHolder Conv3DBackpropInputToV2FusionPass::CreateTransposeNode(
    EsGraphBuilder &builder,
    const EsTensorHolder &input,
    const std::vector<int32_t> &perm,
    const std::string &nodeName)
{
    auto *graph = builder.GetCGraphBuilder()->GetGraph();
    
    auto transposeNode = CompliantNodeBuilder(graph)
        .OpType("Transpose")
        .Name(nodeName.c_str())
        .IrDefInputs({
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"perm", CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .Build();
    
    // Add edge from input to Transpose node
    AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), transposeNode, 0);
    
    // Create perm const node and connect
    auto permNode = builder.CreateVector(perm);
    AddEdgeAndUpdatePeerDesc(*graph, *permNode.GetProducer(), permNode.GetProducerOutIndex(), transposeNode, 1);
    
    // Get output tensor holder
    auto *yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(transposeNode, 0);
    return EsTensorHolder(yHolder);
}

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(const GNode &convBpInputNode)
{
    AscendString nodeName;
    convBpInputNode.GetName(nodeName);
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
            "[REPLACEMENT START] Creating Conv3DBackpropInputV2 for node: %s", nodeName.GetString());
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Enter Replacement for Conv3DBackpropInputToV2FusionPass");
    
    // Get attributes
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = 1;
    std::string dataFormat;
    int64_t opImplModeEnum = 0;
    
    if (!GetNodeAttrs(convBpInputNode, strides, pads, dilations, groups, dataFormat, opImplModeEnum)) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Failed to get node attributes.");
        return nullptr;
    }
    
    // Check if need transpose
    bool needTranspose = CheckTransposeNeeded(convBpInputNode);
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Need transpose: %d", needTranspose);
    
    // Build replacement graph
    auto replaceGraphBuilder = EsGraphBuilder("replacement");
    
    // Create inputs with proper dtype
    // input_size must be DT_INT32, not DT_FLOAT
    auto inputSizeInput = replaceGraphBuilder.CreateInput(INPUT_SIZE_INDEX, "input_size", DataType::DT_INT32, Format::FORMAT_ND, {5});
    auto filterInput = replaceGraphBuilder.CreateInput(FILTER_INDEX);
    auto outBackpropInput = replaceGraphBuilder.CreateInput(OUT_BACKPROP_INDEX);
    
    // Prepare final inputs for Conv3DBackpropInputV2
    EsTensorHolder finalFilter = filterInput;
    EsTensorHolder finalOutBackprop = outBackpropInput;
    std::vector<int64_t> finalStrides = strides;
    std::vector<int64_t> finalDilations = dilations;
    std::string finalDataFormat = dataFormat;
    
    // Create transpose nodes if needed
    if (needTranspose) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Creating transpose nodes.");
        
        // Filter transpose: DHWCN -> NCDHW
        auto filterTranspose = CreateTransposeNode(replaceGraphBuilder, filterInput, 
            FILTER_TRANSPOSE_PERM, "filter_transpose");
        finalFilter = filterTranspose;
        
        // Out_backprop transpose: NDHWC -> NCDHW
        auto outBackpropTranspose = CreateTransposeNode(replaceGraphBuilder, outBackpropInput, 
            DEDY_TRANSPOSE_PERM, "dedy_transpose");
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
    convBpInputNode.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDesc);
    DataType outBackpropDtype = outBackpropDesc.GetDataType();
    bool isFloat32 = outBackpropDtype == DataType::DT_FLOAT;
    bool isHf32OpImplMode = opImplModeEnum == HF32_PRECISION_MODE_INT;
    bool enableHf32 = isFloat32 && isHf32OpImplMode;
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Set enableHf32=%d for Conv3DBackpropInputV2.", enableHf32);
    
    // Create Conv3DBackpropInputV2
    auto conv3dBpInputV2 = Conv3DBackpropInputV2(
        inputSizeInput, finalFilter, finalOutBackprop,
        finalStrides, pads, finalDilations, groups, finalDataFormat.c_str(), enableHf32);
    
    // Get the created node
    GNode conv3dBpInputV2Node = *conv3dBpInputV2.GetProducer();
    
    // Copy additional attributes that might not be set by Conv3DBackpropInputV2 API
    // Based on Conv3DBackpropInput definition and original code
    int64_t offsetX = 0;
    if (convBpInputNode.GetAttr("offset_x", offsetX) == GRAPH_SUCCESS) {
        if (conv3dBpInputV2Node.SetAttr("offset_x", offsetX) != GRAPH_SUCCESS) {
            OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to set offset_x, but continue.");
        }
    }
    
    AscendString padding;
    if (convBpInputNode.GetAttr("padding", padding) == GRAPH_SUCCESS) {
        if (conv3dBpInputV2Node.SetAttr("padding", padding) != GRAPH_SUCCESS) {
            OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to set padding, but continue.");
        }
    }
    
    AscendString autoPad;
    if (convBpInputNode.GetAttr("auto_pad", autoPad) == GRAPH_SUCCESS) {
        if (conv3dBpInputV2Node.SetAttr("auto_pad", autoPad) != GRAPH_SUCCESS) {
            OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to set auto_pad, but continue.");
        }
    }
    
    // Set _op_impl_mode_enum
    int64_t finalOpImplModeEnum = enableHf32 ? opImplModeEnum : 0x1;
    if (conv3dBpInputV2Node.SetAttr("_op_impl_mode_enum", finalOpImplModeEnum) != GRAPH_SUCCESS) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Failed to set _op_impl_mode_enum, but continue.");
    }
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "All attributes copied successfully.");
    
    // Create output transpose if needed: NCDHW -> NDHWC
    EsTensorHolder finalOutput = conv3dBpInputV2;
    if (needTranspose) {
        finalOutput = CreateTransposeNode(replaceGraphBuilder, conv3dBpInputV2, 
            OUTPUT_TRANSPOSE_PERM, "output_transpose");
    }
    
    // Build graph
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({finalOutput});
    
    if (replaceGraph == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Failed to build replacement graph.");
        return nullptr;
    }
    
    // Update output desc
    GNode outputNode = *finalOutput.GetProducer();
    TensorDesc outputDesc;
    convBpInputNode.GetOutputDesc(OUTPUT_INDEX, outputDesc);
    outputNode.UpdateOutputDesc(OUTPUT_INDEX, outputDesc);
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Replacement completed successfully.");
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), 
            "[REPLACEMENT SUCCESS] Node %s fused to Conv3DBackpropInputV2", nodeName.GetString());
    return replaceGraph;
}

// Register as DecomposePass matching Conv3DBackpropInput
REG_DECOMPOSE_PASS(Conv3DBackpropInputToV2FusionPass, {Conv3DBackpropInputToV2::CONV3D_BACKPROP_INPUT})
    .Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
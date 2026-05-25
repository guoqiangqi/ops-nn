/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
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

void Conv3DBackpropInputToV2FusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    inputSizeDescD = TensorDesc();
    filterDescD = TensorDesc();
    outBackpropDescD = TensorDesc();
    outputDescD = TensorDesc();
    isDynamic = false;
}

bool Conv3DBackpropInputToV2FusionPass::CheckSocAndIntrinsic()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
            platformInfo, optionalInfo) != SUCCESS) {
        return false;
    }
    
    const std::string socVersion = platformInfo.str_info.short_soc_version;
    if (SUPPORT_SOC_LIST.find(socVersion) == SUPPORT_SOC_LIST.end()) {
        return false;
    }
    
    if (platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") ==
        platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    
    npuArch = SUPPORT_SOC_LIST.at(socVersion);
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckDtypeAndSaveDescs(const GNode& node)
{
    if (node.GetInputDesc(INPUT_SIZE_INDEX, inputSizeDescD) != GRAPH_SUCCESS ||
        node.GetInputDesc(FILTER_INDEX, filterDescD) != GRAPH_SUCCESS ||
        node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDescD) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, outputDescD) != GRAPH_SUCCESS) {
        return false;
    }
    
    std::string dtypeKey = DtypeToShortString(filterDescD.GetDataType()) + "_" +
                           DtypeToShortString(outBackpropDescD.GetDataType()) + "_" +
                           DtypeToShortString(outputDescD.GetDataType());
    
    return SUPPORTED_DTYPE_KEYS.find(dtypeKey) != SUPPORTED_DTYPE_KEYS.end();
}

bool Conv3DBackpropInputToV2FusionPass::MeetRequirements(const GNode& convBpInputNode)
{
    InitMember();
    
    if (!CheckSocAndIntrinsic()) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "SOC or intrinsic check failed");
        return false;
    }
    
    if (!CheckDtypeAndSaveDescs(convBpInputNode)) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Dtype check failed");
        return false;
    }
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "MeetRequirements passed");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    isDynamic = false;
    
    TensorDesc filterDesc;
    if (node.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS) {
        return false;
    }
    
    if (filterDesc.GetOriginFormat() != FORMAT_DHWCN) {
        return false;
    }
    
    isDynamic = filterDesc.GetShape().GetShapeSize() == -1;
    
    TensorDesc outBackpropDesc;
    if (node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDesc) != GRAPH_SUCCESS) {
        return false;
    }
    
    if (outBackpropDesc.GetOriginFormat() != FORMAT_NDHWC) {
        return false;
    }
    
    isDynamic = isDynamic || outBackpropDesc.GetShape().GetShapeSize() == -1;
    
    std::vector<int64_t> outBackpropShapeVec = outBackpropDesc.GetShape().GetDims();
    if (outBackpropShapeVec.size() != CONV3D_DIM_LENGTH) {
        return false;
    }
    
    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    if (!node.GetAttr("strides", strides) || strides.size() != CONV3D_DIM_LENGTH ||
        !node.GetAttr("dilations", dilations) || dilations.size() != CONV3D_DIM_LENGTH) {
        return false;
    }
    
    if (strides[H_DIM_NDHWC_INDEX] != 2 || strides[W_DIM_NDHWC_INDEX] != 2 ||
        dilations[H_DIM_NDHWC_INDEX] != 1 || dilations[W_DIM_NDHWC_INDEX] != 1) {
        return false;
    }
    
    int64_t groups = 0;
    if (!node.GetAttr("groups", groups) || groups != 1) {
        return false;
    }
    
    TensorDesc outputDesc;
    if (node.GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    
    isDynamic = isDynamic || outputDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic) {
        return false;
    }
    
    std::vector<int64_t> outputShapeVec = outputDesc.GetShape().GetDims();
    std::vector<int64_t> filterShapeVec = filterDesc.GetShape().GetDims();
    
    if (outputShapeVec.size() != CONV3D_DIM_LENGTH || filterShapeVec.size() != CONV3D_DIM_LENGTH) {
        return false;
    }
    
    return CheckShapeWhitelist(outputShapeVec, filterShapeVec, outBackpropShapeVec);
}

bool Conv3DBackpropInputToV2FusionPass::CheckShapeWhitelist(
    const std::vector<int64_t>& outputShape,
    const std::vector<int64_t>& filterShape,
    const std::vector<int64_t>& dedyShape)
{
    auto checkWhitelist = [](const std::vector<int64_t>& shape,
                             const std::vector<std::vector<int64_t>>& whitelist) {
        for (const auto& w : whitelist) {
            if (shape == w) return true;
        }
        return false;
    };
    
    return checkWhitelist(outputShape, OUTPUT_SHAPE_WHITELIST) &&
           checkWhitelist(filterShape, FILTER_SHAPE_WHITELIST) &&
           checkWhitelist(dedyShape, DEDY_SHAPE_WHITELIST);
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
    AscendString nodeName;
    node.GetName(nodeName);
    
    const AscendString STRIDES_ATTR = "strides";
    const AscendString PADS_ATTR = "pads";
    const AscendString DILATIONS_ATTR = "dilations";
    const AscendString GROUPS_ATTR = "groups";
    const AscendString DATA_FORMAT_ATTR = "data_format";
    const AscendString OP_IMPL_MODE_ENUM_ATTR = "_op_impl_mode_enum";
    
    if (node.GetAttr(STRIDES_ATTR, strides) != GRAPH_SUCCESS ||
        node.GetAttr(PADS_ATTR, pads) != GRAPH_SUCCESS ||
        node.GetAttr(DILATIONS_ATTR, dilations) != GRAPH_SUCCESS ||
        node.GetAttr(GROUPS_ATTR, groups) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Get attrs from %s failed", nodeName.GetString());
        return false;
    }
    
    AscendString dataFormatAscend;
    if (node.GetAttr(DATA_FORMAT_ATTR, dataFormatAscend) == GRAPH_SUCCESS) {
        dataFormat = dataFormatAscend.GetString();
    } else {
        dataFormat = "NDHWC";
    }
    
    node.GetAttr(OP_IMPL_MODE_ENUM_ATTR, opImplModeEnum);
    return true;
}

EsTensorHolder Conv3DBackpropInputToV2FusionPass::CreateTransposeNode(
    EsGraphBuilder& builder,
    const EsTensorHolder& input,
    const std::vector<int32_t>& perm,
    const std::string& nodeName)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr) {
        return {};
    }
    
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
    
    if (AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(),
                                 transposeNode, 0) != GRAPH_SUCCESS) {
        return {};
    }
    
    auto permNode = builder.CreateVector(perm);
    if (AddEdgeAndUpdatePeerDesc(*graph, *permNode.GetProducer(), permNode.GetProducerOutIndex(),
                                 transposeNode, 1) != GRAPH_SUCCESS) {
        return {};
    }
    
    auto* yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(transposeNode, 0);
    return (yHolder != nullptr) ? EsTensorHolder(yHolder) : EsTensorHolder();
}

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(const GNode& convBpInputNode)
{
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Replacement start");
    
    std::vector<int64_t> stridesAttr;
    std::vector<int64_t> padsAttr;
    std::vector<int64_t> dilationsAttr;
    int64_t groupsAttr = 0;
    std::string dataFormatAttr;
    int64_t opImplModeEnumAttr = 0;
    
    if (!GetNodeAttrs(convBpInputNode, stridesAttr, padsAttr, dilationsAttr,
                      groupsAttr, dataFormatAttr, opImplModeEnumAttr)) {
        return nullptr;
    }
    
    bool needTranspose = false;
    
    auto replaceGraphBuilder = EsGraphBuilder("replacement");
    auto [inputSizeInput, filterInput, outBackpropInput] = replaceGraphBuilder.CreateInputs<3>();
    
    EsTensorHolder finalFilter = filterInput;
    EsTensorHolder finalOutBackprop = outBackpropInput;
    std::vector<int64_t> finalStrides = stridesAttr;
    std::vector<int64_t> finalDilations = dilationsAttr;
    std::string finalDataFormat = dataFormatAttr;
    
    if (needTranspose) {
        finalFilter = CreateTransposeNode(replaceGraphBuilder, filterInput,
                                          FILTER_TRANSPOSE_PERM, "filter_transpose");
        finalOutBackprop = CreateTransposeNode(replaceGraphBuilder, outBackpropInput,
                                               DEDY_TRANSPOSE_PERM, "dedy_transpose");
        
        if (finalStrides.size() == CONV3D_DIM_LENGTH) {
            std::rotate(finalStrides.begin() + 1, finalStrides.begin() + 4, finalStrides.end());
        }
        if (finalDilations.size() == CONV3D_DIM_LENGTH) {
            std::rotate(finalDilations.begin() + 1, finalDilations.begin() + 4, finalDilations.end());
        }
        finalDataFormat = "NCDHW";
    }
    
    bool enableHf32Attr = (outBackpropDescD.GetDataType() == DataType::DT_FLOAT) &&
                          (opImplModeEnumAttr == HF32_PRECISION_MODE_INT);
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "=== Conv3DBackpropInputV2 Parameters ===");
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "inputSizeInput: producer=%p, outIndex=%d",
            inputSizeInput.GetProducer(), inputSizeInput.GetProducerOutIndex());
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "finalFilter: producer=%p, outIndex=%d",
            finalFilter.GetProducer(), finalFilter.GetProducerOutIndex());
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "finalOutBackprop: producer=%p, outIndex=%d",
            finalOutBackprop.GetProducer(), finalOutBackprop.GetProducerOutIndex());
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "finalStrides: size=%zu, values=[%ld,%ld,%ld,%ld,%ld]",
            finalStrides.size(),
            finalStrides.size() > 0 ? finalStrides[0] : 0,
            finalStrides.size() > 1 ? finalStrides[1] : 0,
            finalStrides.size() > 2 ? finalStrides[2] : 0,
            finalStrides.size() > 3 ? finalStrides[3] : 0,
            finalStrides.size() > 4 ? finalStrides[4] : 0);
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "padsAttr: size=%zu, values=[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld]",
            padsAttr.size(),
            padsAttr.size() > 0 ? padsAttr[0] : 0, padsAttr.size() > 1 ? padsAttr[1] : 0,
            padsAttr.size() > 2 ? padsAttr[2] : 0, padsAttr.size() > 3 ? padsAttr[3] : 0,
            padsAttr.size() > 4 ? padsAttr[4] : 0, padsAttr.size() > 5 ? padsAttr[5] : 0,
            padsAttr.size() > 6 ? padsAttr[6] : 0, padsAttr.size() > 7 ? padsAttr[7] : 0,
            padsAttr.size() > 8 ? padsAttr[8] : 0, padsAttr.size() > 9 ? padsAttr[9] : 0);
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "finalDilations: size=%zu, values=[%ld,%ld,%ld,%ld,%ld]",
            finalDilations.size(),
            finalDilations.size() > 0 ? finalDilations[0] : 0,
            finalDilations.size() > 1 ? finalDilations[1] : 0,
            finalDilations.size() > 2 ? finalDilations[2] : 0,
            finalDilations.size() > 3 ? finalDilations[3] : 0,
            finalDilations.size() > 4 ? finalDilations[4] : 0);
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "groupsAttr: %ld", groupsAttr);
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "finalDataFormat: %s", finalDataFormat.c_str());
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "enableHf32Attr: %d", enableHf32Attr);
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "opImplModeEnumAttr: %ld", opImplModeEnumAttr);
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "filterDescD dtype: %s, format: %d",
            ge::TypeUtils::DataTypeToSerialString(filterDescD.GetDataType()).c_str(),
            static_cast<int>(filterDescD.GetFormat()));
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "outBackpropDescD dtype: %s, format: %d",
            ge::TypeUtils::DataTypeToSerialString(outBackpropDescD.GetDataType()).c_str(),
            static_cast<int>(outBackpropDescD.GetFormat()));
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "=== End Parameters ===");
    
    auto conv3dBpInputV2 = Conv3DBackpropInputV2(
        inputSizeInput, finalFilter, finalOutBackprop,
        finalStrides, padsAttr, finalDilations, groupsAttr,
        finalDataFormat.c_str(), enableHf32Attr);
    
    auto conv3dBpInputV2Node = conv3dBpInputV2.GetProducer();
    
    if (conv3dBpInputV2Node->UpdateInputDesc(INPUT_SIZE_INDEX, inputSizeDescD) != GRAPH_SUCCESS ||
        conv3dBpInputV2Node->UpdateInputDesc(FILTER_INDEX, filterDescD) != GRAPH_SUCCESS ||
        conv3dBpInputV2Node->UpdateInputDesc(OUT_BACKPROP_INDEX, outBackpropDescD) != GRAPH_SUCCESS ||
        conv3dBpInputV2Node->UpdateOutputDesc(OUTPUT_INDEX, outputDescD) != GRAPH_SUCCESS) {
        return nullptr;
    }
    
    conv3dBpInputV2Node->SetAttr("_op_impl_mode_enum", opImplModeEnumAttr);
    
    return replaceGraphBuilder.BuildAndReset({conv3dBpInputV2});
}

REG_DECOMPOSE_PASS(Conv3DBackpropInputToV2FusionPass, {Conv3DBackpropInputToV2::CONV3D_BACKPROP_INPUT})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
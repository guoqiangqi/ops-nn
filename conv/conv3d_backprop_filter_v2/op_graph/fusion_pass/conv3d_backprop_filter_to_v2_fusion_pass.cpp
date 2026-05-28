/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_filter_to_v2_fusion_pass.h"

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
using namespace Conv3DBackpropFilterToV2;

static std::vector<int64_t> CalcTransposeShape(const std::vector<int64_t>& inShape, const std::vector<int32_t>& perm)
{
    std::vector<int64_t> outShape;
    for (size_t i = 0; i < perm.size() && i < inShape.size(); ++i) {
        if (perm[i] >= 0 && static_cast<size_t>(perm[i]) < inShape.size()) {
            outShape.push_back(inShape[perm[i]]);
        }
    }
    return outShape;
}

void Conv3DBackpropFilterToV2FusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    srcInputDesc = TensorDesc();
    srcFilterSizeDesc = TensorDesc();
    srcGradInputDesc = TensorDesc();
    srcGradFilterDesc = TensorDesc();
    isDynamic = false;
    outputOriginFormat = Format::FORMAT_NCDHW;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckSocAndIntrinsic()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "GetPlatformInfoWithOutSocVersion failed");
        return false;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    if (SUPPORT_SOC_LIST.find(soc) == SUPPORT_SOC_LIST.end() ||
        platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") ==
            platformInfo.ai_core_intrinsic_dtype_map.end()) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "SOC %s not supported or intrinsic not found", soc.c_str());
        return false;
    }
    npuArch = SUPPORT_SOC_LIST.at(soc);
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckDtypeAndSaveDescs(const GNode& node)
{
    if (node.GetInputDesc(X_INDEX, srcInputDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(FILTER_SIZE_INDEX, srcFilterSizeDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(OUT_BACKPROP_INDEX, srcGradInputDesc) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, srcGradFilterDesc) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Get input/output desc failed");
        return false;
    }
    DataType inputDtype = srcInputDesc.GetDataType();
    DataType gradInputDtype = srcGradInputDesc.GetDataType();
    DataType gradFilterDtype = srcGradFilterDesc.GetDataType();
    if (SUPPORTED_DTYPES.find(inputDtype) == SUPPORTED_DTYPES.end() ||
        SUPPORTED_DTYPES.find(gradInputDtype) == SUPPORTED_DTYPES.end() ||
        SUPPORTED_DTYPES.find(gradFilterDtype) == SUPPORTED_DTYPES.end()) {
        OP_LOGE(
            CONV3D_BACKPROP_FILTER.GetString(), "Unsupported dtype: input=%s, gradInput=%s, gradFilter=%s",
            DtypeToShortString(inputDtype).c_str(), DtypeToShortString(gradInputDtype).c_str(),
            DtypeToShortString(gradFilterDtype).c_str());
        return false;
    }
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::MeetRequirements(const GNode& convBpFilterNode)
{
    InitMember();
    if (!CheckSocAndIntrinsic() || !CheckDtypeAndSaveDescs(convBpFilterNode)) {
        OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "SOC or dtype check failed");
        return false;
    }
    OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "MeetRequirements passed");
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    outputOriginFormat = srcGradFilterDesc.GetOriginFormat();
    if (outputOriginFormat == Format::FORMAT_NCDHW) {
        OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "outputFormat is ncdhw, need not insert transpose node.");
        return false;
    }

    isDynamic = srcInputDesc.GetShape().GetShapeSize() == -1 || srcGradInputDesc.GetShape().GetShapeSize() == -1 ||
                srcGradFilterDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic) {
        OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "all shape must be specify.");
        return false;
    }
    auto gradFilterShapeVec = srcGradFilterDesc.GetShape().GetDims();
    if (gradFilterShapeVec.size() != CONV3D_DIM_LENGTH) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "gradFilter shape size %zu != %d", gradFilterShapeVec.size(),
            CONV3D_DIM_LENGTH);
        return false;
    }

    int64_t cin = 0;
    int64_t cout = 0;
    int64_t di = 0;
    if (outputOriginFormat == Format::FORMAT_NDHWC) {
        cin = gradFilterShapeVec[C_DIM_NDHWC_INDEX];
        cout = gradFilterShapeVec[N_DIM_NDHWC_INDEX];
        auto inputShapeVec = srcInputDesc.GetShape().GetDims();
        if (inputShapeVec.size() != CONV3D_DIM_LENGTH) {
            OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "input shape size %zu != %d for NDHWC format", inputShapeVec.size(),
                CONV3D_DIM_LENGTH);
            return false;
        }
        di = inputShapeVec[D_DIM_NDHWC_INDEX];
    } else {
        // DHWCN format
        cin = gradFilterShapeVec[C_DIM_DHWCN_INDEX];
        cout = gradFilterShapeVec[N_DIM_DHWCN_INDEX];
        auto inputShapeVec = srcInputDesc.GetShape().GetDims();
        if (inputShapeVec.size() != CONV3D_DIM_LENGTH) {
            OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "input shape size %zu != %d for DHWCN format", inputShapeVec.size(),
                CONV3D_DIM_LENGTH);
            return false;
        }
        di = inputShapeVec[D_DIM_NCDHW_INDEX];
    }
    if (di * cin * cout >= CONDICTION_DIVIDE_K) {
        OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "need satisfy divide K.");
        return false;
    }

    OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "Transpose needed");
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::GetNodeAttrs(
    const GNode& node, std::vector<int64_t>& strides, std::vector<int64_t>& pads, std::vector<int64_t>& dilations,
    int64_t& groups, std::string& dataFormat, int64_t& opImplModeEnum)
{
    AscendString name;
    node.GetName(name);
    if (node.GetAttr("strides", strides) != GRAPH_SUCCESS || node.GetAttr("pads", pads) != GRAPH_SUCCESS ||
        node.GetAttr("dilations", dilations) != GRAPH_SUCCESS || node.GetAttr("groups", groups) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Get attrs from %s failed", name.GetString());
        return false;
    }
    AscendString fmt;
    dataFormat = (node.GetAttr("data_format", fmt) == GRAPH_SUCCESS) ? fmt.GetString() : "NCDHW";
    node.GetAttr("_op_impl_mode_enum", opImplModeEnum);
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::CreateTransposeNode(
    EsGraphBuilder& builder, const EsTensorHolder& input, const std::vector<int32_t>& perm, const std::string& name,
    Format format, EsTensorHolder& output, TensorDesc& outDesc)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "graph is nullptr in CreateTransposeNode");
        return false;
    }
    auto* producer = input.GetProducer();
    if (producer == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "input producer is nullptr in CreateTransposeNode");
        return false;
    }
    TensorDesc inDesc;
    producer->GetOutputDesc(input.GetProducerOutIndex(), inDesc);
    auto transposeNode = CompliantNodeBuilder(graph)
                             .OpType("Transpose")
                             .Name(name.c_str())
                             .IrDefInputs(
                                 {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"perm", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();
    if (AddEdgeAndUpdatePeerDesc(*graph, *producer, 0, transposeNode, 0) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Add edge for transpose input failed");
        return false;
    }
    transposeNode.UpdateInputDesc(0, inDesc);
    auto permTensorHolder = builder.CreateVector(perm);
    auto* permTensorProducer = permTensorHolder.GetProducer();
    if (permTensorProducer == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "perm producer is nullptr");
        return false;
    }
    if (AddEdgeAndUpdatePeerDesc(*graph, *permTensorProducer, 0, transposeNode, 1) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Add edge for transpose perm failed");
        return false;
    }
    TensorDesc permTensorDesc;
    permTensorProducer->GetOutputDesc(0, permTensorDesc);
    transposeNode.UpdateInputDesc(1, permTensorDesc);

    outDesc.SetDataType(inDesc.GetDataType());
    auto outShape = CalcTransposeShape(inDesc.GetShape().GetDims(), perm);
    outDesc.SetShape(Shape(outShape));
    outDesc.SetOriginShape(Shape(outShape));
    outDesc.SetFormat(format);
    outDesc.SetOriginFormat(format);
    transposeNode.UpdateOutputDesc(0, outDesc);

    output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(transposeNode, 0));
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::CreateOutputWithTranspose(
    EsGraphBuilder& builder, const EsTensorHolder& conv3dBackpropFilterV2Tensor, GNode* conv3dBackpropFilterV2Node,
    EsTensorHolder& transposedOutputTensor)
{
    if (conv3dBackpropFilterV2Node == nullptr) {
        OP_LOGE(
            CONV3D_BACKPROP_FILTER.GetString(), "conv3dBackpropFilterV2Node is nullptr in CreateOutputWithTranspose");
        return false;
    }
    TensorDesc ncdhwDesc;
    ncdhwDesc.SetDataType(srcGradFilterDesc.GetDataType());
    auto outputShapeVec = srcGradFilterDesc.GetShape().GetDims();
    std::vector<int64_t> gradOutputShapeSize;
    if (outputOriginFormat == Format::FORMAT_NDHWC) {
        gradOutputShapeSize = {
            outputShapeVec[N_DIM_NDHWC_INDEX], outputShapeVec[C_DIM_NDHWC_INDEX], outputShapeVec[D_DIM_NDHWC_INDEX],
            outputShapeVec[H_DIM_NDHWC_INDEX], outputShapeVec[W_DIM_NDHWC_INDEX]};
    } else {
        // DHWCN format否
        gradOutputShapeSize = {
            outputShapeVec[N_DIM_DHWCN_INDEX], outputShapeVec[C_DIM_DHWCN_INDEX], outputShapeVec[D_DIM_DHWCN_INDEX],
            outputShapeVec[H_DIM_DHWCN_INDEX], outputShapeVec[W_DIM_DHWCN_INDEX]};
    }
    ncdhwDesc.SetShape(Shape(gradOutputShapeSize));
    ncdhwDesc.SetOriginShape(Shape(gradOutputShapeSize));
    ncdhwDesc.SetFormat(Format::FORMAT_NCDHW);
    ncdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
    conv3dBackpropFilterV2Node->UpdateOutputDesc(OUTPUT_INDEX, ncdhwDesc);

    std::vector<int32_t> transposePerm =
        (outputOriginFormat == Format::FORMAT_NDHWC) ? TRANSPOSE_PERM_NDHWC : TRANSPOSE_PERM_DHWCN;
    TensorDesc transposedOutputDesc;
    if (!CreateTransposeNode(
            builder, conv3dBackpropFilterV2Tensor, transposePerm, "output_transpose", outputOriginFormat,
            transposedOutputTensor, transposedOutputDesc)) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Create output transpose node failed");
        return false;
    }
    return true;
}

GraphUniqPtr Conv3DBackpropFilterToV2FusionPass::Replacement(const GNode& convBpFilterNode)
{
    OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "Replacement start");
    std::vector<int64_t> strides, pads, dilations;
    int64_t groups = 0, implMode = 0;
    std::string format;
    if (!GetNodeAttrs(convBpFilterNode, strides, pads, dilations, groups, format, implMode)) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "GetNodeAttrs failed in Replacement");
        return nullptr;
    }

    bool needTranspose = CheckTransposeNeeded(convBpFilterNode);

    // Create input placeholders
    auto builder = EsGraphBuilder("replacement");
    auto [x, filterSize, outBackprop] = builder.CreateInputs<3>();

    // Create Conv3DBackpropFilterV2
    bool hf32 = srcGradInputDesc.GetDataType() == DataType::DT_FLOAT && implMode == HF32_PRECISION_MODE_INT;
    auto conv3dBackpropFilterV2Tensor =
        Conv3DBackpropFilterV2(x, filterSize, outBackprop, strides, pads, dilations, groups, format.c_str(), hf32);
    auto* conv3dBackpropFilterV2Node = conv3dBackpropFilterV2Tensor.GetProducer();
    if (conv3dBackpropFilterV2Node == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Create Conv3DBackpropFilterV2 node failed");
        return nullptr;
    }
    conv3dBackpropFilterV2Node->SetAttr("_op_impl_mode_enum", implMode);
    conv3dBackpropFilterV2Node->UpdateInputDesc(X_INDEX, srcInputDesc);
    conv3dBackpropFilterV2Node->UpdateInputDesc(FILTER_SIZE_INDEX, srcFilterSizeDesc);
    conv3dBackpropFilterV2Node->UpdateInputDesc(OUT_BACKPROP_INDEX, srcGradInputDesc);
    EsTensorHolder finalOutputTensor = conv3dBackpropFilterV2Tensor;
    if (needTranspose) {
        if (!CreateOutputWithTranspose(
                builder, conv3dBackpropFilterV2Tensor, conv3dBackpropFilterV2Node, finalOutputTensor)) {
            OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Create output with transpose failed");
            return nullptr;
        }
    } else {
        conv3dBackpropFilterV2Node->UpdateOutputDesc(OUTPUT_INDEX, srcGradFilterDesc);
    }

    return builder.BuildAndReset({finalOutputTensor});
}

REG_DECOMPOSE_PASS(Conv3DBackpropFilterToV2FusionPass, {Conv3DBackpropFilterToV2::CONV3D_BACKPROP_FILTER})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
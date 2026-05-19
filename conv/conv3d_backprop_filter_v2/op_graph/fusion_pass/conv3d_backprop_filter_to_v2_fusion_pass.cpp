/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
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

static void SetFullTensorDesc(TensorDesc& desc, const TensorDesc& src)
{
    desc.SetDataType(src.GetDataType());
    desc.SetShape(src.GetShape());
    desc.SetFormat(src.GetFormat());
    desc.SetOriginShape(src.GetShape());
    desc.SetOriginFormat(src.GetFormat());
}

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

static Format CalcTransposeFormat(const std::vector<int32_t>& perm)
{
    if (perm == std::vector<int32_t>{0, 2, 3, 4, 1}) {
        return Format::FORMAT_NDHWC;
    }
    if (perm == std::vector<int32_t>{2, 3, 4, 1, 0}) {
        return Format::FORMAT_DHWCN;
    }
    return Format::FORMAT_ND;
}

void Conv3DBackpropFilterToV2FusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    xDescD = TensorDesc();
    filterSizeDescD = TensorDesc();
    outBackpropDescD = TensorDesc();
    outputDescD = TensorDesc();
    isDynamic = false;
    originFormat = Format::FORMAT_NCDHW;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckSocAndIntrinsic()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        return false;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    if (SUPPORT_SOC_LIST.find(soc) == SUPPORT_SOC_LIST.end() ||
        platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") ==
            platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    npuArch = SUPPORT_SOC_LIST.at(soc);
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckDtypeAndSaveDescs(const GNode& node)
{
    if (node.GetInputDesc(X_INDEX, xDescD) != GRAPH_SUCCESS ||
        node.GetInputDesc(FILTER_SIZE_INDEX, filterSizeDescD) != GRAPH_SUCCESS ||
        node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDescD) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, outputDescD) != GRAPH_SUCCESS) {
        return false;
    }
    DataType xDtype = xDescD.GetDataType();
    DataType outBackpropDtype = outBackpropDescD.GetDataType();
    DataType outputDtype = outputDescD.GetDataType();
    if (SUPPORTED_DTYPES.find(xDtype) == SUPPORTED_DTYPES.end() ||
        SUPPORTED_DTYPES.find(outBackpropDtype) == SUPPORTED_DTYPES.end() ||
        SUPPORTED_DTYPES.find(outputDtype) == SUPPORTED_DTYPES.end()) {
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
    TensorDesc outputDesc;
    if (node.GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    originFormat = outputDesc.GetOriginFormat();
    if (originFormat == Format::FORMAT_NCDHW) {
        OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "outputFormat is ncdhw, need not insert transpose node.");
        return false;
    }
    
    // Check dynamic shape
    isDynamic = xDescD.GetShape().GetShapeSize() == -1 || outBackpropDescD.GetShape().GetShapeSize() == -1 ||
                outputDescD.GetShape().GetShapeSize() == -1;
    if (isDynamic) {
        OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "all shape must be specify.");
        return false;
    }
    
    auto outputShapeVec = outputDesc.GetShape().GetDims();
    if (outputShapeVec.size() != CONV3D_DIM_LENGTH) {
        return false;
    }
    
    // Calculate divide K condition
    int64_t cin = 0;
    int64_t cout = 0;
    int64_t di = 0;
    
    if (originFormat == Format::FORMAT_NDHWC) {
        cin = outputShapeVec[C_DIM_NDHWC_INDEX];
        cout = outputShapeVec[N_DIM_NDHWC_INDEX];
        auto inputShapeVec = xDescD.GetShape().GetDims();
        if (inputShapeVec.size() != CONV3D_DIM_LENGTH) {
            return false;
        }
        di = inputShapeVec[D_DIM_NDHWC_INDEX];
    } else {
        // DHWCN format
        cin = outputShapeVec[C_DIM_DHWCN_INDEX];
        cout = outputShapeVec[N_DIM_DHWCN_INDEX];
        auto inputShapeVec = xDescD.GetShape().GetDims();
        if (inputShapeVec.size() != CONV3D_DIM_LENGTH) {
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
    const GNode& node, std::vector<int64_t>& strides, std::vector<int64_t>& pads,
    std::vector<int64_t>& dilations, int64_t& groups, std::string& dataFormat, int64_t& opImplModeEnum)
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

EsTensorHolder Conv3DBackpropFilterToV2FusionPass::CreateTransposeNode(
    EsGraphBuilder& builder, const EsTensorHolder& input, const std::vector<int32_t>& perm, const std::string& name)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr) {
        return {};
    }
    auto* producer = input.GetProducer();
    if (producer == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "input producer is nullptr in CreateTransposeNode");
        return {};
    }
    TensorDesc inDesc;
    producer->GetOutputDesc(input.GetProducerOutIndex(), inDesc);
    auto node = CompliantNodeBuilder(graph)
                    .OpType("Transpose")
                    .Name(name.c_str())
                    .IrDefInputs(
                        {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"perm", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();
    if (AddEdgeAndUpdatePeerDesc(*graph, *producer, 0, node, 0) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Add edge for transpose input failed");
        return {};
    }
    node.UpdateInputDesc(0, inDesc);
    auto permNode = builder.CreateVector(perm);
    auto* permProducer = permNode.GetProducer();
    if (permProducer == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "perm producer is nullptr");
        return {};
    }
    if (AddEdgeAndUpdatePeerDesc(*graph, *permProducer, 0, node, 1) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Add edge for transpose perm failed");
        return {};
    }
    TensorDesc permDesc;
    permProducer->GetOutputDesc(0, permDesc);
    node.UpdateInputDesc(1, permDesc);

    TensorDesc outDesc;
    outDesc.SetDataType(inDesc.GetDataType());
    auto outShape = CalcTransposeShape(inDesc.GetShape().GetDims(), perm);
    outDesc.SetShape(Shape(outShape));
    outDesc.SetOriginShape(Shape(outShape));
    outDesc.SetFormat(CalcTransposeFormat(perm));
    outDesc.SetOriginFormat(CalcTransposeFormat(perm));
    node.UpdateOutputDesc(0, outDesc);

    return EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

GraphUniqPtr Conv3DBackpropFilterToV2FusionPass::Replacement(const GNode& convBpFilterNode)
{
    OP_LOGD(CONV3D_BACKPROP_FILTER.GetString(), "Replacement start");
    std::vector<int64_t> strides, pads, dilations;
    int64_t groups = 0, implMode = 0;
    std::string format;
    if (!GetNodeAttrs(convBpFilterNode, strides, pads, dilations, groups, format, implMode)) {
        return nullptr;
    }

    bool needTranspose = CheckTransposeNeeded(convBpFilterNode);

    // Create input placeholders
    auto builder = EsGraphBuilder("replacement");
    auto [x, filterSize, outBackprop] = builder.CreateInputs<3>();

    // Create Conv3DBackpropFilterV2
    bool hf32 = outBackpropDescD.GetDataType() == DataType::DT_FLOAT && implMode == HF32_PRECISION_MODE_INT;
    auto conv = Conv3DBackpropFilterV2(x, filterSize, outBackprop, strides, pads, dilations, groups, format.c_str(), hf32);
    auto* convNode = conv.GetProducer();
    if (convNode == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_FILTER.GetString(), "Create Conv3DBackpropFilterV2 node failed");
        return nullptr;
    }
    convNode->SetAttr("_op_impl_mode_enum", implMode);
    convNode->UpdateInputDesc(X_INDEX, xDescD);
    convNode->UpdateInputDesc(FILTER_SIZE_INDEX, filterSizeDescD);
    convNode->UpdateInputDesc(OUT_BACKPROP_INDEX, outBackpropDescD);
    EsTensorHolder finalOut = conv;
    if (needTranspose) {
        // Update output descriptor for transpose
        TensorDesc ncdhwDesc;
        ncdhwDesc.SetDataType(outputDescD.GetDataType());
        auto outputShapeVec = outputDescD.GetShape().GetDims();
        std::vector<int64_t> gradOutputShapeSize;
        if (originFormat == Format::FORMAT_NDHWC) {
            gradOutputShapeSize = {
                outputShapeVec[N_DIM_NDHWC_INDEX], outputShapeVec[C_DIM_NDHWC_INDEX], outputShapeVec[D_DIM_NDHWC_INDEX],
                outputShapeVec[H_DIM_NDHWC_INDEX], outputShapeVec[W_DIM_NDHWC_INDEX]};
        } else {
            // DHWCN format
            gradOutputShapeSize = {
                outputShapeVec[N_DIM_DHWCN_INDEX], outputShapeVec[C_DIM_DHWCN_INDEX], outputShapeVec[D_DIM_DHWCN_INDEX],
                outputShapeVec[H_DIM_DHWCN_INDEX], outputShapeVec[W_DIM_DHWCN_INDEX]};
        }
        ncdhwDesc.SetShape(Shape(gradOutputShapeSize));
        ncdhwDesc.SetOriginShape(Shape(gradOutputShapeSize));
        ncdhwDesc.SetFormat(Format::FORMAT_NCDHW);
        ncdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
        convNode->UpdateOutputDesc(OUTPUT_INDEX, ncdhwDesc);
        
        // Add transpose node
        std::vector<int32_t> transposePerm = (originFormat == Format::FORMAT_NDHWC) ? TRANSPOSE_PERM_NDHWC : TRANSPOSE_PERM_DHWCN;
        finalOut = CreateTransposeNode(builder, conv, transposePerm, "output_transpose");
    } else {
        convNode->UpdateOutputDesc(OUTPUT_INDEX, outputDescD);
    }

    return builder.BuildAndReset({finalOut});
}

REG_DECOMPOSE_PASS(Conv3DBackpropFilterToV2FusionPass, {Conv3DBackpropFilterToV2::CONV3D_BACKPROP_FILTER})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
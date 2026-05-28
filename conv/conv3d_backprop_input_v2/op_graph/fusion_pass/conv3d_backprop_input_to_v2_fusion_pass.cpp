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


static std::vector<int64_t> CalcTransposeShape(const std::vector<int64_t>& inputShape, const std::vector<int32_t>& perm)
{
    std::vector<int64_t> retShape;
    for (size_t i = 0; i < perm.size() && i < inputShape.size(); ++i) {
        // 添加越界保护：检查 perm[i] 是否在 inputShape 的有效范围内
        if (perm[i] >= 0 && static_cast<size_t>(perm[i]) < inputShape.size()) {
            retShape.push_back(inputShape[perm[i]]);
        }
    }
    return retShape;
}

static std::vector<int64_t> NdHwcToNcdhw(const std::vector<int64_t>& ndhwc)
{
    return ndhwc.size() == 5 ? std::vector<int64_t>{ndhwc[0], ndhwc[4], ndhwc[1], ndhwc[2], ndhwc[3]} : ndhwc;
}

static void SetPlaceholderDesc(EsTensorHolder& node, int64_t idx, const TensorDesc& desc)
{
    auto* producer = node.GetProducer();
    if (producer == nullptr)
        return;
    producer->UpdateOutputDesc(static_cast<uint32_t>(idx), desc);
}

// 检查 shape 是否在 whitelist 中
static bool InWhitelist(const std::vector<int64_t>& shape, const std::vector<std::vector<int64_t>>& list)
{
    return std::find(list.begin(), list.end(), shape) != list.end();
}

void Conv3DBackpropInputToV2FusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    srcInSizeDesc = TensorDesc();
    srcFltDesc = TensorDesc();
    srcDedyDesc = TensorDesc();
    srcOutDesc = TensorDesc();
    isDynamic = false;
}

bool Conv3DBackpropInputToV2FusionPass::CheckSocAndIntrinsic()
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

bool Conv3DBackpropInputToV2FusionPass::CheckDtypeAndSaveDescs(const GNode& node)
{
    if (node.GetInputDesc(INPUT_SIZE_INDEX, srcInSizeDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(FILTER_INDEX, srcFltDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(OUT_BACKPROP_INDEX, srcDedyDesc) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, srcOutDesc) != GRAPH_SUCCESS) {
        return false;
    }
    // 检查 filter/out_backprop/output 的 dtype 是否在支持的范围内
    DataType filterDtype = srcFltDesc.GetDataType();
    DataType dedyDtype = srcDedyDesc.GetDataType();
    DataType outputDtype = srcOutDesc.GetDataType();
    if (SUPPORTED_DTYPES.find(filterDtype) == SUPPORTED_DTYPES.end() ||
        SUPPORTED_DTYPES.find(dedyDtype) == SUPPORTED_DTYPES.end() ||
        SUPPORTED_DTYPES.find(outputDtype) == SUPPORTED_DTYPES.end()) {
        return false;
    }
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::MeetRequirements(const GNode& convBpInputNode)
{
    InitMember();
    if (!CheckSocAndIntrinsic() || !CheckDtypeAndSaveDescs(convBpInputNode)) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "SOC or dtype check failed");
        return false;
    }
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "SOC or dtype check passed");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    std::vector<int64_t> strides, dilations;
    int64_t groups = 0;
    if (node.GetAttr("strides", strides) != GRAPH_SUCCESS || node.GetAttr("dilations", dilations) != GRAPH_SUCCESS ||
        node.GetAttr("groups", groups) != GRAPH_SUCCESS || strides.size() != CONV3D_DIM_LENGTH ||
        dilations.size() != CONV3D_DIM_LENGTH || groups != 1) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose not needed: attr check failed or groups != 1");
        return false;
    }
    if (strides[H_DIM_NDHWC_INDEX] != 2 || strides[W_DIM_NDHWC_INDEX] != 2 || dilations[H_DIM_NDHWC_INDEX] != 1 ||
        dilations[W_DIM_NDHWC_INDEX] != 1) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose not needed: strides or dilations constraint not met");
        return false;
    }

    isDynamic = srcFltDesc.GetShape().GetShapeSize() == -1 || srcDedyDesc.GetShape().GetShapeSize() == -1 || srcOutDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose not needed: dynamic shape detected");
        return false;
    }

    auto outShape = srcOutDesc.GetShape().GetDims();
    auto fltShape = srcFltDesc.GetShape().GetDims();
    if (outShape.size() != CONV3D_DIM_LENGTH || fltShape.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose not needed: output or filter shape dim != 5");
        return false;
    }

    if (!InWhitelist(outShape, OUTPUT_SHAPE_WHITELIST) || !InWhitelist(fltShape, FILTER_SHAPE_WHITELIST) ||
        !InWhitelist(srcDedyDesc.GetShape().GetDims(), DEDY_SHAPE_WHITELIST)) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose not needed: shape not in whitelist");
        return false;
    }

    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose needed");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::GetNodeAttrs(
    const GNode& node, std::vector<int64_t>& strides, std::vector<int64_t>& pads, std::vector<int64_t>& dilations,
    int64_t& groups, std::string& fmt, int64_t& opImplModeEnum)
{
    AscendString name;
    node.GetName(name);
    if (node.GetAttr("strides", strides) != GRAPH_SUCCESS || node.GetAttr("pads", pads) != GRAPH_SUCCESS ||
        node.GetAttr("dilations", dilations) != GRAPH_SUCCESS || node.GetAttr("groups", groups) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Get attrs from %s failed", name.GetString());
        return false;
    }
    AscendString formatStr;
    fmt = (node.GetAttr("data_format", formatStr) == GRAPH_SUCCESS) ? formatStr.GetString() : "NDHWC";
    node.GetAttr("_op_impl_mode_enum", opImplModeEnum);
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CreateTransposeNode(
    EsGraphBuilder& builder, const EsTensorHolder& input, const std::vector<int32_t>& perm, const std::string& name,
    Format format, EsTensorHolder& output, TensorDesc& outDesc)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr)
        return false;
    auto* producer = input.GetProducer();
    if (producer == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "input producer is nullptr in CreateTransposeNode");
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
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Add edge for transpose input failed");
        return false;
    }
    transposeNode.UpdateInputDesc(0, inDesc);
    auto permTensorHolder = builder.CreateVector(perm);
    auto* permTensorProducer = permTensorHolder.GetProducer();
    if (permTensorProducer == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "perm producer is nullptr");
        return false;
    }
    if (AddEdgeAndUpdatePeerDesc(*graph, *permTensorProducer, 0, transposeNode, 1) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Add edge for transpose perm failed");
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

bool Conv3DBackpropInputToV2FusionPass::CreateOutputWithTranspose(ge::es::EsGraphBuilder& builder, const ge::es::EsTensorHolder& conv3dBpInputV2,
    ge::GNode* conv3dBpInputV2Node, ge::es::EsTensorHolder& transOutput)
{
    TensorDesc outNcdhwDesc;
    outNcdhwDesc.SetDataType(srcOutDesc.GetDataType());
    auto ndhwc = NdHwcToNcdhw(srcOutDesc.GetShape().GetDims());
    outNcdhwDesc.SetShape(Shape(ndhwc));
    outNcdhwDesc.SetOriginShape(Shape(ndhwc));
    outNcdhwDesc.SetFormat(Format::FORMAT_NCDHW);
    outNcdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
    conv3dBpInputV2Node->UpdateOutputDesc(OUTPUT_INDEX, outNcdhwDesc);
    TensorDesc transOutDesc;
    if (!CreateTransposeNode(builder, conv3dBpInputV2, OUTPUT_TRANSPOSE_PERM, "output_transpose",
                             srcOutDesc.GetFormat(), transOutput, transOutDesc)) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Create output transpose node failed");
        return false;
    }
    return true;
}

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(const GNode& convBpInputNode)
{
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Replacement start");
    std::vector<int64_t> strides, pads, dilations;
    int64_t groups = 0, implMode = 0;
    std::string fmt;
    if (!GetNodeAttrs(convBpInputNode, strides, pads, dilations, groups, fmt, implMode))
        return nullptr;

    bool needTranspose = CheckTransposeNeeded(convBpInputNode);

    // 创建输入 placeholder
    auto builder = EsGraphBuilder("replacement");
    auto [inputSize, filter, dedy] = builder.CreateInputs<3>();
    SetPlaceholderDesc(inputSize, 0, srcInSizeDesc);
    SetPlaceholderDesc(filter, 0, srcFltDesc);
    SetPlaceholderDesc(dedy, 0, srcDedyDesc);

    std::string finalFmt = fmt;
    EsTensorHolder transFlt = filter, transDedy = dedy;
    std::vector<int64_t> transStrides = strides, transDils = dilations;
    TensorDesc transFltDesc = srcFltDesc, transDedyDesc = srcDedyDesc;
    if (needTranspose) {
        if (!CreateTransposeNode(builder, filter, FILTER_TRANSPOSE_PERM, "filter_transpose",
                                 Format::FORMAT_NCDHW, transFlt, transFltDesc)) {
            OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Create filter transpose node failed");
            return nullptr;
        }
        if (!CreateTransposeNode(builder, dedy, DEDY_TRANSPOSE_PERM, "dedy_transpose",
                                 Format::FORMAT_NCDHW, transDedy, transDedyDesc)) {
            OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Create dedy transpose node failed");
            return nullptr;
        }
        std::rotate(transStrides.begin() + 1, transStrides.begin() + 4, transStrides.end());
        std::rotate(transDils.begin() + 1, transDils.begin() + 4, transDils.end());
        finalFmt = "NCDHW";
    }

    bool hf32 = srcDedyDesc.GetDataType() == DataType::DT_FLOAT && implMode == HF32_PRECISION_MODE_INT;
    auto conv3dBpInputV2 = Conv3DBackpropInputV2(inputSize, transFlt, transDedy, transStrides, pads, transDils,
                                      groups, finalFmt.c_str(), hf32);
    auto* conv3dBpInputV2Node = conv3dBpInputV2.GetProducer();
    if (conv3dBpInputV2Node == nullptr) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Create Conv3DBackpropInputV2 node failed");
        return nullptr;
    }
    conv3dBpInputV2Node->SetAttr("_op_impl_mode_enum", implMode);
    conv3dBpInputV2Node->UpdateInputDesc(INPUT_SIZE_INDEX, srcInSizeDesc);
    conv3dBpInputV2Node->UpdateInputDesc(FILTER_INDEX, transFltDesc);
    conv3dBpInputV2Node->UpdateInputDesc(OUT_BACKPROP_INDEX, transDedyDesc);
    conv3dBpInputV2Node->UpdateOutputDesc(OUTPUT_INDEX, srcOutDesc);

    EsTensorHolder finalOut = conv3dBpInputV2;
    if (needTranspose && !CreateOutputWithTranspose(builder, conv3dBpInputV2, conv3dBpInputV2Node, finalOut)) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Create output with transpose failed");
        return nullptr;
    }

    return builder.BuildAndReset({finalOut});
}

REG_DECOMPOSE_PASS(Conv3DBackpropInputToV2FusionPass, {Conv3DBackpropInputToV2::CONV3D_BACKPROP_INPUT})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
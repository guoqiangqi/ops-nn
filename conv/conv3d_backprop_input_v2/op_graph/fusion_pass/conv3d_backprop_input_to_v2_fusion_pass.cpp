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

// ===================== 辅助函数 =====================

// 设置 TensorDesc 的完整属性（dtype, shape, format, originShape, originFormat）
static void SetFullTensorDesc(TensorDesc& desc, const TensorDesc& src)
{
    desc.SetDataType(src.GetDataType());
    desc.SetShape(src.GetShape());
    desc.SetFormat(src.GetFormat());
    desc.SetOriginShape(src.GetShape());
    desc.SetOriginFormat(src.GetFormat());
}

// 根据 perm 计算 Transpose 输出的 shape
static std::vector<int64_t> CalcTransposeShape(const std::vector<int64_t>& inShape, const std::vector<int32_t>& perm)
{
    std::vector<int64_t> outShape;
    for (size_t i = 0; i < perm.size() && i < inShape.size(); ++i) {
        outShape.push_back(inShape[perm[i]]);
    }
    return outShape;
}

// 根据 perm 计算 Transpose 输出的 format（DHWCN/NDHWC -> NCDHW）
static Format CalcTransposeFormat(const std::vector<int32_t>& perm)
{
    if (perm == std::vector<int32_t>{4, 3, 0, 1, 2} || perm == std::vector<int32_t>{0, 4, 1, 2, 3}) {
        return Format::FORMAT_NCDHW;
    }
    return Format::FORMAT_ND;
}

// NDHWC shape -> NCDHW shape: [N,D,H,W,C] -> [N,C,D,H,W]
static std::vector<int64_t> NdHwcToNcdhw(const std::vector<int64_t>& ndhwc)
{
    return ndhwc.size() == 5 ? std::vector<int64_t>{ndhwc[0], ndhwc[4], ndhwc[1], ndhwc[2], ndhwc[3]} : ndhwc;
}

// 设置 placeholder 输入节点的 TensorDesc
static void SetPlaceholderDesc(GNode* producer, int64_t idx, const TensorDesc& src)
{
    if (producer == nullptr) return;
    TensorDesc desc;
    producer->GetOutputDesc(static_cast<uint32_t>(idx), desc);
    SetFullTensorDesc(desc, src);
    producer->UpdateOutputDesc(static_cast<uint32_t>(idx), desc);
}

// 检查 shape 是否在 whitelist 中
static bool InWhitelist(const std::vector<int64_t>& shape, const std::vector<std::vector<int64_t>>& list)
{
    return std::find(list.begin(), list.end(), shape) != list.end();
}

// ===================== 类成员函数 =====================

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
    if (node.GetInputDesc(INPUT_SIZE_INDEX, inputSizeDescD) != GRAPH_SUCCESS ||
        node.GetInputDesc(FILTER_INDEX, filterDescD) != GRAPH_SUCCESS ||
        node.GetInputDesc(OUT_BACKPROP_INDEX, outBackpropDescD) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, outputDescD) != GRAPH_SUCCESS) {
        return false;
    }
    std::string key = DtypeToShortString(filterDescD.GetDataType()) + "_" +
                      DtypeToShortString(outBackpropDescD.GetDataType()) + "_" +
                      DtypeToShortString(outputDescD.GetDataType());
    return SUPPORTED_DTYPE_KEYS.find(key) != SUPPORTED_DTYPE_KEYS.end();
}

bool Conv3DBackpropInputToV2FusionPass::MeetRequirements(const GNode& convBpInputNode)
{
    InitMember();
    if (!CheckSocAndIntrinsic() || !CheckDtypeAndSaveDescs(convBpInputNode)) {
        OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "SOC or dtype check failed");
        return false;
    }
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "MeetRequirements passed");
    return true;
}

// 检查输入 format 和 strides/dilations/groups 条件
bool Conv3DBackpropInputToV2FusionPass::CheckInputFormatAndAttrs(const GNode& node, TensorDesc& filterDesc)
{
    if (node.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS || filterDesc.GetOriginFormat() != FORMAT_DHWCN) {
        return false;
    }
    TensorDesc dedyDesc;
    if (node.GetInputDesc(OUT_BACKPROP_INDEX, dedyDesc) != GRAPH_SUCCESS || dedyDesc.GetOriginFormat() != FORMAT_NDHWC) {
        return false;
    }
    if (dedyDesc.GetShape().GetDims().size() != CONV3D_DIM_LENGTH) return false;
    
    std::vector<int64_t> strides, dilations;
    int64_t groups = 0;
    if (node.GetAttr("strides", strides) != GRAPH_SUCCESS ||
        node.GetAttr("dilations", dilations) != GRAPH_SUCCESS ||
        node.GetAttr("groups", groups) != GRAPH_SUCCESS ||
        strides.size() != CONV3D_DIM_LENGTH || dilations.size() != CONV3D_DIM_LENGTH || groups != 1) {
        return false;
    }
    if (strides[H_DIM_NDHWC_INDEX] != 2 || strides[W_DIM_NDHWC_INDEX] != 2 ||
        dilations[H_DIM_NDHWC_INDEX] != 1 || dilations[W_DIM_NDHWC_INDEX] != 1) {
        return false;
    }
    isDynamic = filterDesc.GetShape().GetShapeSize() == -1 || dedyDesc.GetShape().GetShapeSize() == -1;
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    TensorDesc filterDesc;
    if (!CheckInputFormatAndAttrs(node, filterDesc)) return false;
    
    TensorDesc outputDesc;
    if (node.GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS) return false;
    isDynamic = isDynamic || outputDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic) return false;
    
    auto outShape = outputDesc.GetShape().GetDims();
    auto filtShape = filterDesc.GetShape().GetDims();
    if (outShape.size() != CONV3D_DIM_LENGTH || filtShape.size() != CONV3D_DIM_LENGTH) return false;
    
    TensorDesc dedyDesc;
    node.GetInputDesc(OUT_BACKPROP_INDEX, dedyDesc);
    if (!InWhitelist(outShape, OUTPUT_SHAPE_WHITELIST) ||
        !InWhitelist(filtShape, FILTER_SHAPE_WHITELIST) ||
        !InWhitelist(dedyDesc.GetShape().GetDims(), DEDY_SHAPE_WHITELIST)) return false;
    
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Transpose needed");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CheckShapeWhitelist(
    const std::vector<int64_t>& outputShape, const std::vector<int64_t>& filterShape,
    const std::vector<int64_t>& dedyShape)
{
    return InWhitelist(outputShape, OUTPUT_SHAPE_WHITELIST) &&
           InWhitelist(filterShape, FILTER_SHAPE_WHITELIST) &&
           InWhitelist(dedyShape, DEDY_SHAPE_WHITELIST);
}

bool Conv3DBackpropInputToV2FusionPass::GetNodeAttrs(
    const GNode& node, std::vector<int64_t>& strides, std::vector<int64_t>& pads,
    std::vector<int64_t>& dilations, int64_t& groups, std::string& dataFormat, int64_t& opImplModeEnum)
{
    AscendString name;
    node.GetName(name);
    if (node.GetAttr("strides", strides) != GRAPH_SUCCESS ||
        node.GetAttr("pads", pads) != GRAPH_SUCCESS ||
        node.GetAttr("dilations", dilations) != GRAPH_SUCCESS ||
        node.GetAttr("groups", groups) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Get attrs from %s failed", name.GetString());
        return false;
    }
    AscendString fmt;
    dataFormat = (node.GetAttr("data_format", fmt) == GRAPH_SUCCESS) ? fmt.GetString() : "NDHWC";
    node.GetAttr("_op_impl_mode_enum", opImplModeEnum);
    return true;
}

// ===================== 创建 Transpose 节点 =====================

EsTensorHolder Conv3DBackpropInputToV2FusionPass::CreateTransposeNode(
    EsGraphBuilder& builder, const EsTensorHolder& input, const std::vector<int32_t>& perm, const std::string& name)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr) return {};
    
    // 获取输入描述
    TensorDesc inDesc;
    input.GetProducer()->GetOutputDesc(input.GetProducerOutIndex(), inDesc);
    
    // 构建 Transpose 节点
    auto node = CompliantNodeBuilder(graph).OpType("Transpose").Name(name.c_str())
        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                      {"perm", CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    
    // 设置输入描述
    if (AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), 0, node, 0) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Add edge for transpose input failed");
        return {};
    }
    node.UpdateInputDesc(0, inDesc);
    auto permNode = builder.CreateVector(perm);
    if (AddEdgeAndUpdatePeerDesc(*graph, *permNode.GetProducer(), 0, node, 1) != GRAPH_SUCCESS) {
        OP_LOGE(CONV3D_BACKPROP_INPUT.GetString(), "Add edge for transpose perm failed");
        return {};
    }
    TensorDesc permDesc;
    permNode.GetProducer()->GetOutputDesc(0, permDesc);
    node.UpdateInputDesc(1, permDesc);

    // 计算并设置输出描述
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

// ===================== 创建 Conv3DBackpropInputV2 节点 =====================

EsTensorHolder Conv3DBackpropInputToV2FusionPass::CreateConvNode(
    EsGraphBuilder& builder, const EsTensorHolder& inputSize, const EsTensorHolder& filter,
    const EsTensorHolder& dedy, const std::vector<int64_t>& strides, const std::vector<int64_t>& pads,
    const std::vector<int64_t>& dilations, int64_t groups, const std::string& format, bool hf32)
{
    auto conv = Conv3DBackpropInputV2(inputSize, filter, dedy, strides, pads, dilations, groups, format.c_str(), hf32);
    auto* node = conv.GetProducer();
    
    // 更新输入描述
    TensorDesc filtDesc, dedyDesc;
    filter.GetProducer()->GetOutputDesc(filter.GetProducerOutIndex(), filtDesc);
    dedy.GetProducer()->GetOutputDesc(dedy.GetProducerOutIndex(), dedyDesc);
    node->UpdateInputDesc(INPUT_SIZE_INDEX, inputSizeDescD);
    node->UpdateInputDesc(FILTER_INDEX, filtDesc);
    node->UpdateInputDesc(OUT_BACKPROP_INDEX, dedyDesc);
    
    return conv;
}

// 设置 NCDHW 输出描述并创建输出 Transpose
EsTensorHolder Conv3DBackpropInputToV2FusionPass::CreateOutputWithTranspose(
    EsGraphBuilder& builder, const EsTensorHolder& conv, GNode* convNode)
{
    TensorDesc ncdhwDesc;
    ncdhwDesc.SetDataType(outputDescD.GetDataType());
    auto ncdhwShape = NdHwcToNcdhw(outputDescD.GetShape().GetDims());
    ncdhwDesc.SetShape(Shape(ncdhwShape));
    ncdhwDesc.SetOriginShape(Shape(ncdhwShape));
    ncdhwDesc.SetFormat(Format::FORMAT_NCDHW);
    ncdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
    convNode->UpdateOutputDesc(OUTPUT_INDEX, ncdhwDesc);
    return CreateTransposeNode(builder, conv, OUTPUT_TRANSPOSE_PERM, "output_transpose");
}

// ===================== Replacement 主函数 =====================

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(const GNode& convBpInputNode)
{
    OP_LOGD(CONV3D_BACKPROP_INPUT.GetString(), "Replacement start");
    
    std::vector<int64_t> strides, pads, dilations;
    int64_t groups = 0, implMode = 0;
    std::string format;
    if (!GetNodeAttrs(convBpInputNode, strides, pads, dilations, groups, format, implMode)) return nullptr;
    
    bool needTranspose = CheckTransposeNeeded(convBpInputNode);
    
    // 创建输入 placeholder
    auto builder = EsGraphBuilder("replacement");
    auto [inputSize, filter, dedy] = builder.CreateInputs<3>();
    SetPlaceholderDesc(inputSize.GetProducer(), inputSize.GetProducerOutIndex(), inputSizeDescD);
    SetPlaceholderDesc(filter.GetProducer(), filter.GetProducerOutIndex(), filterDescD);
    SetPlaceholderDesc(dedy.GetProducer(), dedy.GetProducerOutIndex(), outBackpropDescD);
    
    // 转换输入（如果需要）
    EsTensorHolder finalFilter = filter, finalDedy = dedy;
    std::vector<int64_t> finalStrides = strides, finalDilations = dilations;
    std::string finalFormat = format;
    
    if (needTranspose) {
        finalFilter = CreateTransposeNode(builder, filter, FILTER_TRANSPOSE_PERM, "filter_transpose");
        finalDedy = CreateTransposeNode(builder, dedy, DEDY_TRANSPOSE_PERM, "dedy_transpose");
        std::rotate(finalStrides.begin() + 1, finalStrides.begin() + 4, finalStrides.end());
        std::rotate(finalDilations.begin() + 1, finalDilations.begin() + 4, finalDilations.end());
        finalFormat = "NCDHW";
    }
    
    // 创建 Conv3DBackpropInputV2
    bool hf32 = outBackpropDescD.GetDataType() == DataType::DT_FLOAT && implMode == HF32_PRECISION_MODE_INT;
    auto conv = CreateConvNode(builder, inputSize, finalFilter, finalDedy, finalStrides, pads, finalDilations, groups, finalFormat, hf32);
    auto* convNode = conv.GetProducer();
    convNode->SetAttr("_op_impl_mode_enum", implMode);
    
    // 设置输出
    EsTensorHolder finalOut = conv;
    if (needTranspose) {
        finalOut = CreateOutputWithTranspose(builder, conv, convNode);
    } else {
        convNode->UpdateOutputDesc(OUTPUT_INDEX, outputDescD);
    }
    
    return builder.BuildAndReset({finalOut});
}

REG_DECOMPOSE_PASS(Conv3DBackpropInputToV2FusionPass, {Conv3DBackpropInputToV2::CONV3D_BACKPROP_INPUT})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
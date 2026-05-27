/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#include "conv3d_backprop_input_to_v2_fusion_pass.h"

#include <algorithm>

#include "es_nn_ops.h"
#include "log/log.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;
using namespace Conv3DBackpropInputToV2;
using namespace Conv3DBackpropFusionUtils;

static bool InWhitelist(const std::vector<int64_t>& shape, const std::vector<std::vector<int64_t>>& list)
{
    return std::find(list.begin(), list.end(), shape) != list.end();
}

bool Conv3DBackpropInputToV2FusionPass::SaveDescsAndCheckDtype(const GNode& node)
{
    if (node.GetInputDesc(INPUT_SIZE_INDEX, descInfo_.input0Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(FILTER_INDEX, descInfo_.input1Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(OUT_BACKPROP_INDEX, descInfo_.outBackpropDesc) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, descInfo_.outputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    if (!Conv3DBackpropFusionUtilsPass::IsSupportedDtype(descInfo_.input1Desc.GetDataType()) ||
        !Conv3DBackpropFusionUtilsPass::IsSupportedDtype(descInfo_.outBackpropDesc.GetDataType()) ||
        !Conv3DBackpropFusionUtilsPass::IsSupportedDtype(descInfo_.outputDesc.GetDataType())) {
        return false;
    }
    return true;
}

AscendString Conv3DBackpropInputToV2FusionPass::GetNodeType() const
{
    return CONV3D_BACKPROP_INPUT;
}

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    
    TensorDesc filterDesc;
    if (node.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS || filterDesc.GetOriginFormat() != FORMAT_DHWCN) {
        return false;
    }
    TensorDesc dedyDesc;
    if (node.GetInputDesc(OUT_BACKPROP_INDEX, dedyDesc) != GRAPH_SUCCESS || dedyDesc.GetOriginFormat() != FORMAT_NDHWC) {
        return false;
    }

    TensorDesc outputDesc;
    if (node.GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    
    isDynamic_ = isDynamic_ || filterDesc.GetShape().GetShapeSize() == -1 || dedyDesc.GetShape().GetShapeSize() == -1 || outputDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic_) {
        return false;
    }

    auto outShape = outputDesc.GetShape().GetDims();
    auto filtShape = filterDesc.GetShape().GetDims();
    if (outShape.size() != CONV3D_DIM_LENGTH || filtShape.size() != CONV3D_DIM_LENGTH) {
        return false;
    }

    if (!InWhitelist(outShape, OUTPUT_SHAPE_WHITELIST) || !InWhitelist(filtShape, FILTER_SHAPE_WHITELIST) ||
        !InWhitelist(dedyDesc.GetShape().GetDims(), DEDY_SHAPE_WHITELIST)) {
        return false;
    }

    OP_LOGD(GetNodeType().GetString(), "Transpose needed");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::UpdateConvNode(const EsTensorHolder& conv,
    const EsTensorHolder& input, const EsTensorHolder& filter, const EsTensorHolder& dedy)
{
    auto* node = conv.GetProducer();
    if (node == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "conv.GetProducer() returned nullptr in CreateConvNode");
        return false;
    }

    TensorDesc inputDesc, filtDesc, dedyDesc;
    auto* inputProducer = input.GetProducer();
    if (inputProducer == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "input producer is nullptr in UpdateConvNode");
        return false;
    }
    inputProducer->GetOutputDesc(input.GetProducerOutIndex(), inputDesc);

    auto* filterProducer = filter.GetProducer();
    if (filterProducer == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "filter producer is nullptr in CreateConvNode");
        return false;
    }
    filterProducer->GetOutputDesc(filter.GetProducerOutIndex(), filtDesc);

    auto* dedyProducer = dedy.GetProducer();
    if (dedyProducer == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "dedy producer is nullptr in CreateConvNode");
        return false;
    }
    dedyProducer->GetOutputDesc(dedy.GetProducerOutIndex(), dedyDesc);

    node->UpdateInputDesc(INPUT_SIZE_INDEX, inputDesc);
    node->UpdateInputDesc(FILTER_INDEX, filtDesc);
    node->UpdateInputDesc(OUT_BACKPROP_INDEX, dedyDesc);
    node->SetAttr("_op_impl_mode_enum", baseAttrs_.opImplModeEnum);
    return true;
}

EsTensorHolder Conv3DBackpropInputToV2FusionPass::CreateOutputWithTranspose(
    EsGraphBuilder& builder, const EsTensorHolder& conv, GNode* convNode)
{
    if (convNode == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "convNode is nullptr in CreateOutputWithTranspose");
        return {};
    }
    TensorDesc ncdhwDesc;
    ncdhwDesc.SetDataType(descInfo_.outputDesc.GetDataType());
    auto ndhwc = descInfo_.outputDesc.GetShape().GetDims();
    auto ncdhwShape = ndhwc.size() == 5 ? std::vector<int64_t>{ndhwc[0], ndhwc[4], ndhwc[1], ndhwc[2], ndhwc[3]} : ndhwc;
    ncdhwDesc.SetShape(Shape(ncdhwShape));
    ncdhwDesc.SetOriginShape(Shape(ncdhwShape));
    ncdhwDesc.SetFormat(Format::FORMAT_NCDHW);
    ncdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
    convNode->UpdateOutputDesc(OUTPUT_INDEX, ncdhwDesc);
    return CreateTransposeNode(builder, conv, OUTPUT_TRANSPOSE_PERM, "output_transpose", descInfo_.outputDesc.GetFormat());
}

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(const GNode& convBpInputNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");
    if (!GetNodeAttrs(convBpInputNode)) {
        return nullptr;
    }

    bool needTranspose = CheckTransposeNeeded(convBpInputNode);

    // Create input placeholders
    auto builder = EsGraphBuilder("replacement");
    auto [inputSize, filter, dedy] = builder.CreateInputs<3>();
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(inputSize.GetProducer(), inputSize.GetProducerOutIndex(), descInfo_.input0Desc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(filter.GetProducer(), filter.GetProducerOutIndex(), descInfo_.input1Desc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(dedy.GetProducer(), dedy.GetProducerOutIndex(), descInfo_.outBackpropDesc);

    EsTensorHolder finalFilter = filter, finalDedy = dedy;
    std::vector<int64_t> finalStrides = baseAttrs_.strides, finalDilations = baseAttrs_.dilations;
    std::string finalFormat = baseAttrs_.dataFormat;
    if (needTranspose) {
        finalFilter = CreateTransposeNode(builder, filter, FILTER_TRANSPOSE_PERM, "filter_transpose", Format::FORMAT_NCDHW);
        finalDedy = CreateTransposeNode(builder, dedy, DEDY_TRANSPOSE_PERM, "dedy_transpose", Format::FORMAT_NCDHW);
        std::rotate(finalStrides.begin() + 1, finalStrides.begin() + 4, finalStrides.end());
        std::rotate(finalDilations.begin() + 1, finalDilations.begin() + 4, finalDilations.end());
        finalFormat = "NCDHW";
    }
    // Create Conv3DBackpropInputV2
    bool hf32 = descInfo_.outBackpropDesc.GetDataType() == DataType::DT_FLOAT && baseAttrs_.opImplModeEnum == HF32_PRECISION_MODE_INT;
    auto conv = Conv3DBackpropInputV2(inputSize, finalFilter, finalDedy, finalStrides, baseAttrs_.pads, finalDilations, baseAttrs_.groups, finalFormat.c_str(), hf32);
    UpdateConvNode(conv, inputSize, finalFilter, finalDedy);
    EsTensorHolder finalOut = conv;
    if (needTranspose) {
        finalOut = CreateOutputWithTranspose(builder, conv, conv.GetProducer());
    } else {
        conv.GetProducer()->UpdateOutputDesc(OUTPUT_INDEX, descInfo_.outputDesc);
    }

    return builder.BuildAndReset({finalOut});
}

REG_DECOMPOSE_PASS(Conv3DBackpropInputToV2FusionPass, {Conv3DBackpropInputToV2::CONV3D_BACKPROP_INPUT})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
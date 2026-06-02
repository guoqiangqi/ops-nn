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
#include "log/log.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;
using namespace Conv3DBackpropFusionUtils;

AscendString Conv3DBackpropInputToV2FusionPass::GetNodeType() const { return CONV3D_BACKPROP_INPUT_V2_PASS; }

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded()
{
    if (srcFltDesc.GetOriginFormat() != FORMAT_DHWCN) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: filter format is not DHWCN");
        return false;
    }

    if (srcDedyDesc.GetOriginFormat() != FORMAT_NDHWC) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: out_backprop format is not NDHWC");
        return false;
    }

    bool isDynamic = srcFltDesc.GetShape().GetShapeSize() == -1 || srcDedyDesc.GetShape().GetShapeSize() == -1 ||
                srcOutDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: dynamic shape detected");
        return false;
    }

    auto outShape = srcOutDesc.GetShape().GetDims();
    auto fltShape = srcFltDesc.GetShape().GetDims();
    if (outShape.size() != CONV3D_DIM_LENGTH || fltShape.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: filter or y shape dim != 5");
        return false;
    }

    if (!Conv3DBackpropFusionUtilsPass::InWhitelist(outShape, outputShapeWhitelist) ||
        !Conv3DBackpropFusionUtilsPass::InWhitelist(fltShape, filterShapeWhitelist) ||
        !Conv3DBackpropFusionUtilsPass::InWhitelist(srcDedyDesc.GetShape().GetDims(), dedyShapeWhitelist)) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: shape not in whitelist");
        return false;
    }

    if (conv3dBpAttr.strides.size() != CONV3D_DIM_LENGTH ||
        conv3dBpAttr.dilations.size() != CONV3D_DIM_LENGTH || conv3dBpAttr.groups != 1) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: attr check failed or groups != 1");
        return false;
    }

    if (conv3dBpAttr.strides[H_DIM_NDHWC_INDEX] != 2 || conv3dBpAttr.strides[W_DIM_NDHWC_INDEX] != 2 ||
        conv3dBpAttr.dilations[H_DIM_NDHWC_INDEX] != 1 || conv3dBpAttr.dilations[W_DIM_NDHWC_INDEX] != 1) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: strides or dilations constraint not met");
        return false;
    }

    OP_LOGD(GetNodeType().GetString(), "Transpose needed");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CreateOutputWithTranspose(
    EsGraphBuilder& builder, const EsTensorHolder& conv3dBpInputV2, GNode* conv3dBpInputV2Node,
    EsTensorHolder& transOutput)
{
    TensorDesc outNcdhwDesc;
    outNcdhwDesc.SetDataType(srcOutDesc.GetDataType());
    auto ndhwc = srcOutDesc.GetShape().GetDims();
    auto ncdhw ={ndhwc[N_DIM_NDHWC_INDEX], ndhwc[C_DIM_NDHWC_INDEX],ndhwc[D_DIM_NDHWC_INDEX], ndhwc[H_DIM_NDHWC_INDEX], ndhwc[W_DIM_NDHWC_INDEX]};
    outNcdhwDesc.SetShape(Shape(ncdhw));
    outNcdhwDesc.SetOriginShape(Shape(ncdhw));
    outNcdhwDesc.SetFormat(Format::FORMAT_NCDHW);
    outNcdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
    conv3dBpInputV2Node->UpdateOutputDesc(OUTPUT_INDEX, outNcdhwDesc);

    auto config = TransposeNodeConfig::Create(
        conv3dBpInputV2, OUTPUT_TRANSPOSE_PERM, "y_transpose", srcOutDesc.GetFormat());
    
    TensorDesc transOutDesc;
    OP_CHECK_IF(!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
                builder, config, transOutput, transOutDesc, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Create y transpose node failed"), return false);
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::Creatconv3dBpInputTransposeGraph(
    EsGraphBuilder& builder, EsTensorHolder& conv3dBpInputTrans, EsTensorHolder& inputSize, EsTensorHolder& filter,
    EsTensorHolder& dedy)
{
    EsTensorHolder transFlt;
    TensorDesc transFltDesc;
    auto fltConfig = TransposeNodeConfig::Create(
        filter, FILTER_TRANSPOSE_PERM, "filter_transpose", Format::FORMAT_NCDHW);
    OP_CHECK_IF(!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
                builder, fltConfig, transFlt, transFltDesc, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Create filter transpose node failed"), return false);

    auto dedyConfig = TransposeNodeConfig::Create(
        dedy, DEDY_TRANSPOSE_PERM, "dedy_transpose", Format::FORMAT_NCDHW);
    
    EsTensorHolder transDedy;
    TensorDesc transDedyDesc;
    OP_CHECK_IF(!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
                builder, dedyConfig, transDedy, transDedyDesc, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Create out_backprop transpose node failed"), return false);

    std::vector<int64_t> transStrides = conv3dBpAttr.strides;
    std::vector<int64_t> transDils = conv3dBpAttr.dilations;
    std::rotate(transStrides.begin() + 1, transStrides.begin() + 4, transStrides.end());
    std::rotate(transDils.begin() + 1, transDils.begin() + 4, transDils.end());
    std::string finalFmt = "NCDHW";

    auto conv3dBpInputV2 = Conv3DBackpropInputV2(
        inputSize, transFlt, transDedy, transStrides, conv3dBpAttr.pads, transDils, conv3dBpAttr.groups,
        finalFmt.c_str(), conv3dBpAttr.hf32);

    auto* conv3dBpInputV2Node = conv3dBpInputV2.GetProducer();
    OP_CHECK_IF(conv3dBpInputV2Node == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Create Conv3DBackpropInputV2 node failed"), return false);

    conv3dBpInputV2Node->SetAttr("_op_impl_mode_enum", conv3dBpAttr.opImplModeEnum);
    conv3dBpInputV2Node->UpdateInputDesc(CONV3D_BP_V2_INPUT_INDEX, srcInDesc);
    conv3dBpInputV2Node->UpdateInputDesc(CONV3D_BP_V2_FILTER_INDEX, transFltDesc);
    conv3dBpInputV2Node->UpdateInputDesc(CONV3D_BP_V2_OUT_BACKPROP_INDEX, transDedyDesc);
    conv3dBpInputV2Node->UpdateOutputDesc(CONV3D_BP_V2_OUTPUT_INDEX, srcOutDesc);

    OP_CHECK_IF(!CreateOutputWithTranspose(builder, conv3dBpInputV2, conv3dBpInputV2Node, conv3dBpInputTrans),
                OP_LOGE(GetNodeType().GetString(), "Create y with transpose failed"), return false);

    return true;
}

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(const GNode& convBpInputNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    OP_CHECK_IF(!GetNodeDesc(convBpInputNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeDesc failed"), return nullptr);

    OP_CHECK_IF(!GetNodeAttrs(convBpInputNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed"), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    auto [inputSize, filter, dedy] = builder.CreateInputs<3>();

    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(inputSize, 0, srcInDesc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(filter, 0, srcFltDesc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(dedy, 0, srcDedyDesc);

    bool needTranspose = CheckTransposeNeeded();
    if (needTranspose) {
        EsTensorHolder conv3dBpInputTrans;
        if (!Creatconv3dBpInputTransposeGraph(builder, conv3dBpInputTrans, inputSize, filter, dedy)) {
            return nullptr;
        }
        return builder.BuildAndReset(std::vector<EsTensorHolder>{conv3dBpInputTrans});
    }

    auto conv3dBpInputV2 = Conv3DBackpropInputV2(
        inputSize, filter, dedy, conv3dBpAttr.strides, conv3dBpAttr.pads, conv3dBpAttr.dilations,
        conv3dBpAttr.groups, conv3dBpAttr.dataFormat.c_str(), conv3dBpAttr.hf32);

    auto* conv3dBpInputV2Node = conv3dBpInputV2.GetProducer();
    OP_CHECK_IF(conv3dBpInputV2Node == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Create Conv3DBackpropInputV2 node failed"), return nullptr);

    conv3dBpInputV2Node->SetAttr("_op_impl_mode_enum", conv3dBpAttr.opImplModeEnum);
    OP_CHECK_IF(!UpdateNodeInputDescInfo(conv3dBpInputV2Node),
                OP_LOGE(GetNodeType().GetString(), "Update conv3dBpInputV2Node DescInfo failed"), return nullptr);

    return builder.BuildAndReset(std::vector<EsTensorHolder>{conv3dBpInputV2});
}

REG_DECOMPOSE_PASS(Conv3DBackpropInputToV2FusionPass, {Conv3DBackpropFusionUtils::CONV3D_BACKPROP_INPUT})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
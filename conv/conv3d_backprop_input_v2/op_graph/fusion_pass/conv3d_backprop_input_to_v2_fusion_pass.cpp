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

#include "es_nn_ops.h"
#include "log/log.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;
using namespace Conv3DBackpropFusionUtils;

void Conv3DBackpropInputToV2FusionPass::GetInputIndex(int32_t& inputIdx0, int32_t& inputIdx1, int32_t& outBackpropIdx) const
{
    // InputV2的输入索引：input_size(0), filter(1), out_backprop(2)
    inputIdx0 = 0;      // input_size
    inputIdx1 = 1;      // filter
    outBackpropIdx = 2; // out_backprop
}

std::vector<int32_t> Conv3DBackpropInputToV2FusionPass::GetDtypeCheckInputIndices() const
{
    // InputV2: 检查filter（索引1）的dtype，input_size是INT32/INT64不检查
    return {1};
}

AscendString Conv3DBackpropInputToV2FusionPass::GetNodeType() const
{
    return CONV3D_BACKPROP_INPUT;
}

bool Conv3DBackpropInputToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    if (srcFltDesc.GetOriginFormat() != FORMAT_DHWCN) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: filter format is not DHWCN");
        return false;
    }
    
    if (srcDedyDesc.GetOriginFormat() != FORMAT_NDHWC) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: dedy format is not NDHWC");
        return false;
    }

    isDynamic = srcFltDesc.GetShape().GetShapeSize() == -1 || 
                srcDedyDesc.GetShape().GetShapeSize() == -1 ||
                srcOutDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: dynamic shape detected");
        return false;
    }

    auto outShape = srcOutDesc.GetShape().GetDims();
    auto fltShape = srcFltDesc.GetShape().GetDims();
    if (outShape.size() != CONV3D_DIM_LENGTH || fltShape.size() != CONV3D_DIM_LENGTH) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: shape dim != 5");
        return false;
    }

    if (!Conv3DBackpropFusionUtilsPass::InWhitelist(outShape, OUTPUT_SHAPE_WHITELIST) ||
        !Conv3DBackpropFusionUtilsPass::InWhitelist(fltShape, FILTER_SHAPE_WHITELIST) ||
        !Conv3DBackpropFusionUtilsPass::InWhitelist(srcDedyDesc.GetShape().GetDims(), DEDY_SHAPE_WHITELIST)) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: shape not in whitelist");
        return false;
    }

    if (conv3dBpInputAttr.strides.size() != CONV3D_DIM_LENGTH ||
        conv3dBpInputAttr.dilations.size() != CONV3D_DIM_LENGTH ||
        conv3dBpInputAttr.groups != 1) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: attr check failed or groups != 1");
        return false;
    }
    
    if (conv3dBpInputAttr.strides[H_DIM_NDHWC_INDEX] != 2 || 
        conv3dBpInputAttr.strides[W_DIM_NDHWC_INDEX] != 2 ||
        conv3dBpInputAttr.dilations[H_DIM_NDHWC_INDEX] != 1 ||
        conv3dBpInputAttr.dilations[W_DIM_NDHWC_INDEX] != 1) {
        OP_LOGD(GetNodeType().GetString(), "Transpose not needed: strides or dilations constraint not met");
        return false;
    }

    OP_LOGD(GetNodeType().GetString(), "Transpose needed");
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::CreateOutputWithTranspose(
    EsGraphBuilder& builder, 
    const EsTensorHolder& conv3dBpInputV2, 
    GNode* conv3dBpInputV2Node,
    EsTensorHolder& transOutput)
{
    if (conv3dBpInputV2Node == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "convNode is nullptr in CreateOutputWithTranspose");
        return false;
    }
    
    // 设置Conv节点的输出描述为NCDHW格式
    TensorDesc outNcdhwDesc;
    outNcdhwDesc.SetDataType(srcOutDesc.GetDataType());
    auto ncdhw = Conv3DBackpropFusionUtilsPass::NdHwcToNcdhw(srcOutDesc.GetShape().GetDims());
    outNcdhwDesc.SetShape(Shape(ncdhw));
    outNcdhwDesc.SetOriginShape(Shape(ncdhw));
    outNcdhwDesc.SetFormat(Format::FORMAT_NCDHW);
    outNcdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
    conv3dBpInputV2Node->UpdateOutputDesc(OUTPUT_INDEX, outNcdhwDesc);
    
    // 创建输出Transpose节点（NCDHW -> NDHWC）
    TensorDesc transOutDesc;
    if (!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
            builder, conv3dBpInputV2, OUTPUT_TRANSPOSE_PERM, "y_transpose", 
            srcOutDesc.GetFormat(), transOutput, transOutDesc, GetNodeType())) {
        OP_LOGE(GetNodeType().GetString(), "Create y transpose node failed");
        return false;
    }
    return true;
}

bool Conv3DBackpropInputToV2FusionPass::Creatconv3dBpInputTransposeGraph(
    EsGraphBuilder& builder, 
    EsTensorHolder& conv3dBpInputTrans, 
    EsTensorHolder& inputSize,
    EsTensorHolder& filter, 
    EsTensorHolder& dedy)
{
    EsTensorHolder transFlt;
    TensorDesc transFltDesc;
    if (!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
            builder, filter, FILTER_TRANSPOSE_PERM, "filter_transpose", 
            Format::FORMAT_NCDHW, transFlt, transFltDesc, GetNodeType())) {
        OP_LOGE(GetNodeType().GetString(), "Create filter transpose node failed");
        return false;
    }
    
    EsTensorHolder transDedy;
    TensorDesc transDedyDesc;
    if (!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
            builder, dedy, DEDY_TRANSPOSE_PERM, "dedy_transpose", 
            Format::FORMAT_NCDHW, transDedy, transDedyDesc, GetNodeType())) {
        OP_LOGE(GetNodeType().GetString(), "Create dedy transpose node failed");
        return false;
    }
    
    std::vector<int64_t> transStrides = conv3dBpInputAttr.strides;
    std::vector<int64_t> transDils = conv3dBpInputAttr.dilations;
    std::rotate(transStrides.begin() + 1, transStrides.begin() + 4, transStrides.end());
    std::rotate(transDils.begin() + 1, transDils.begin() + 4, transDils.end());
    std::string finalFmt = "NCDHW";
    
    // 构建 Conv3DBackpropInputV2 节点
    auto conv3dBpInputV2 = Conv3DBackpropInputV2(
        inputSize, transFlt, transDedy, transStrides, conv3dBpInputAttr.pads, 
        transDils, conv3dBpInputAttr.groups, finalFmt.c_str(), conv3dBpInputAttr.hf32);

    auto* conv3dBpInputV2Node = conv3dBpInputV2.GetProducer();
    if (conv3dBpInputV2Node == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "Create Conv3DBackpropInputV2 node failed");
        return false;
    }
    
    // 设置实现模式和更新描述
    conv3dBpInputV2Node->SetAttr("_op_impl_mode_enum", conv3dBpInputAttr.opImplModeEnum);
    conv3dBpInputV2Node->UpdateInputDesc(0, srcInSizeDesc);
    conv3dBpInputV2Node->UpdateInputDesc(1, transFltDesc);
    conv3dBpInputV2Node->UpdateInputDesc(2, transDedyDesc);
    conv3dBpInputV2Node->UpdateOutputDesc(0, srcOutDesc);
    
    // 创建输出transpose
    if (!CreateOutputWithTranspose(builder, conv3dBpInputV2, conv3dBpInputV2Node, conv3dBpInputTrans)) {
        OP_LOGE(GetNodeType().GetString(), "Create output with transpose failed");
        return false;
    }
    
    return true;
}

GraphUniqPtr Conv3DBackpropInputToV2FusionPass::Replacement(const GNode& convBpInputNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    // 获取节点属性
    if (!GetNodeAttrs(convBpInputNode)) {
        OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed");
        return nullptr;
    }

    // 创建图构建器和输入
    auto builder = EsGraphBuilder("replacement");
    auto [inputSize, filter, dedy] = builder.CreateInputs<3>();
    
    // 设置placeholder描述
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(inputSize, 0, srcInSizeDesc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(filter, 0, srcFltDesc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(dedy, 0, srcDedyDesc);
    
    // 判断是否需要Transpose
    bool needTranspose = CheckTransposeNeeded(convBpInputNode);
    
    if (needTranspose) {
        // 需要Transpose：调用专门的transpose构图函数
        EsTensorHolder conv3dBpInputTrans;
        if (!Creatconv3dBpInputTransposeGraph(builder, conv3dBpInputTrans, inputSize, filter, dedy)) {
            return nullptr;
        }
        return builder.BuildAndReset(std::vector<EsTensorHolder>{conv3dBpInputTrans});
    } 
    // 不需要Transpose：直接构建Conv3DBackpropInputV2节点
    auto conv3dBpInputV2 = Conv3DBackpropInputV2(
        inputSize, filter, dedy, conv3dBpInputAttr.strides, conv3dBpInputAttr.pads, 
        conv3dBpInputAttr.dilations, conv3dBpInputAttr.groups,
        conv3dBpInputAttr.dataFormat.c_str(), conv3dBpInputAttr.hf32);

    auto* conv3dBpInputV2Node = conv3dBpInputV2.GetProducer();
    if (conv3dBpInputV2Node == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "Create Conv3DBackpropInputV2 node failed");
        return nullptr;
    }

    // 设置实现模式和更新描述
    conv3dBpInputV2Node->SetAttr("_op_impl_mode_enum", conv3dBpInputAttr.opImplModeEnum);
    conv3dBpInputV2Node->UpdateInputDesc(0, srcInSizeDesc);
    conv3dBpInputV2Node->UpdateInputDesc(1, srcFltDesc);
    conv3dBpInputV2Node->UpdateInputDesc(2, srcDedyDesc);
    conv3dBpInputV2Node->UpdateOutputDesc(0, srcOutDesc);
    
    return builder.BuildAndReset(std::vector<EsTensorHolder>{conv3dBpInputV2});
}

REG_DECOMPOSE_PASS(Conv3DBackpropInputToV2FusionPass, {Conv3DBackpropFusionUtils::CONV3D_BACKPROP_INPUT})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
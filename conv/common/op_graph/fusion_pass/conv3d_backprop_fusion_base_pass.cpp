/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_fusion_base_pass.h"
#include "log/log.h"

namespace ops {
using namespace ge;
using namespace Conv3DBackpropFusionUtils;

void Conv3DBackpropFusionBasePass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    srcInDesc = TensorDesc();
    srcFltDesc = TensorDesc();   
    srcDedyDesc = TensorDesc();
    srcOutDesc = TensorDesc();
    conv3dBpAttr.Reset();
}

bool Conv3DBackpropFusionBasePass::CheckSocAndIntrinsic()
{
    return Conv3DBackpropFusionUtilsPass::CheckSocAndIntrinsic(SUPPORT_SOC_LIST, npuArch);
}


bool Conv3DBackpropFusionBasePass::MeetRequirements(const GNode& convBpInputNode)
{
    if (!CheckSocAndIntrinsic()) {
        OP_LOGD(GetNodeType().GetString(), "SOC check failed");
        return false;
    }
    OP_LOGD(GetNodeType().GetString(), "SOC check passed");
    return true;
}

bool Conv3DBackpropFusionBasePass::GetNodeDesc(const GNode& node)
{
    InitMember();
    // 获取输入索引
    int32_t inputIdx0 = 0;
    int32_t inputIdx1 = 1;
    int32_t outBackpropIdx = 2;
    // 获取Tensor描述
    if (node.GetInputDesc(inputIdx0, srcInDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(inputIdx1, srcFltDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(outBackpropIdx, srcDedyDesc) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, srcOutDesc) != GRAPH_SUCCESS) {
        OP_LOGE(GetNodeType().GetString(), "Get input/output desc failed");
        return false;
    }
    return true;
}

bool Conv3DBackpropFusionBasePass::GetNodeAttrs(const GNode& node)
{
    AscendString name;
    node.GetName(name);

    AscendString format;
    if (node.GetAttr("strides", conv3dBpAttr.strides) != GRAPH_SUCCESS ||
        node.GetAttr("pads", conv3dBpAttr.pads) != GRAPH_SUCCESS ||
        node.GetAttr("dilations", conv3dBpAttr.dilations) != GRAPH_SUCCESS ||
        node.GetAttr("groups", conv3dBpAttr.groups) != GRAPH_SUCCESS ||
        node.GetAttr("data_format", format) != GRAPH_SUCCESS ||
        node.GetAttr("_op_impl_mode_enum", conv3dBpAttr.opImplModeEnum) != GRAPH_SUCCESS) {
        OP_LOGE(GetNodeType().GetString(), "Get attrs from %s failed", name.GetString());
        return false;
    }
    
    conv3dBpAttr.dataFormat = std::string(format.GetString());

    conv3dBpAttr.hf32 =
        srcDedyDesc.GetDataType() == DataType::DT_FLOAT && 
        conv3dBpAttr.opImplModeEnum == HF32_PRECISION_MODE_INT;

    conv3dBpAttr.opImplModeEnum = conv3dBpAttr.hf32 ? conv3dBpAttr.opImplModeEnum : 0x1;

    return true;
}

bool Conv3DBackpropFusionBasePass::UpdateNodeInputDescInfo(ge::GNode *node)
{
    if(node->UpdateInputDesc(CONV3D_BP_V2_INPUT_INDEX, srcInDesc) != GRAPH_SUCCESS ||
        node->UpdateInputDesc(CONV3D_BP_V2_FILTER_INDEX, srcFltDesc) != GRAPH_SUCCESS ||
        node->UpdateInputDesc(CONV3D_BP_V2_OUT_BACKPROP_INDEX, srcDedyDesc) != GRAPH_SUCCESS ||
        node->UpdateOutputDesc(CONV3D_BP_V2_OUTPUT_INDEX, srcOutDesc) != GRAPH_SUCCESS){
        OP_LOGE(GetNodeType().GetString(), "Update NodeInputDescInfo failed");
        return false;
    }
    return true;
}

} // namespace ops
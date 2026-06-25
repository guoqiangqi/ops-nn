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
#include "log/log.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;
using namespace ConvBackpropFusionUtils;

AscendString Conv3DBackpropFilterToV2FusionPass::GetNodeType() const
{
    return CONV_BACKPROP_FILTER_V2_PASS;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckTransposeNeeded()
{
    return false;
}

GraphUniqPtr Conv3DBackpropFilterToV2FusionPass::Replacement(const GNode& convBpFilterNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    OP_CHECK_IF(!GetNodeDesc(convBpFilterNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeDesc failed"), return nullptr);
    OP_CHECK_IF(!GetNodeAttrs(convBpFilterNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed"), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    auto [x, filterSize, outBackprop] = builder.CreateInputs<3>();
        
    auto conv3dBackpropFilterV2 = Conv3DBackpropFilterV2(
        x, filterSize, outBackprop, convBpAttr.strides, convBpAttr.pads, 
        convBpAttr.dilations, convBpAttr.groups,
        convBpAttr.dataFormat.c_str(), convBpAttr.hf32);

    auto* conv3dBackpropFilterV2Node = conv3dBackpropFilterV2.GetProducer();
    OP_CHECK_IF(conv3dBackpropFilterV2Node == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Create Conv3DBackpropFilterV2 node failed"), return nullptr);

    conv3dBackpropFilterV2Node->SetAttr("_op_impl_mode_enum", convBpAttr.opImplModeEnum);
    OP_CHECK_IF(!UpdateNodeInputDescInfo(conv3dBackpropFilterV2Node),
                OP_LOGE(GetNodeType().GetString(), "Update conv3dBackpropFilterV2Node DescInfo failed"),
                return nullptr);

    return builder.BuildAndReset(std::vector<EsTensorHolder>{conv3dBackpropFilterV2});
}

REG_DECOMPOSE_PASS(Conv3DBackpropFilterToV2FusionPass, {CONV_BACKPROP_FILTER})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops

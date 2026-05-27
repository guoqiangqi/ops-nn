/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_fusion_base_pass.h"

#include "log/log.h"

namespace ops {
using namespace Conv3DBackpropFusionUtils;
using namespace ge;
using namespace ge::es;
using namespace fusion;

void Conv3DBackpropFusionBasePass::InitMember()
{
    descInfo_ = BackpropDescInfo();
    baseAttrs_ = BackpropBaseAttrs();
    isDynamic_ = false;
    npuArch_ = NpuArch::DAV_RESV;
    originFormat_ = Format::FORMAT_NCDHW;
    ResetSubclassMembers();
}

bool Conv3DBackpropFusionBasePass::CheckSocAndIntrinsic()
{
    return Conv3DBackpropFusionUtilsPass::CheckSocAndIntrinsic(
        SUPPORT_SOC_LIST, "Intrinsic_data_move_out2l1_dn2nz", npuArch_);
}

bool Conv3DBackpropFusionBasePass::GetNodeAttrs(const GNode& node)
{
    AscendString nodeType = GetNodeType();
    std::string defaultFormat = (nodeType.GetString() == std::string("Conv3DBackpropInput")) ? "NDHWC" : "NCDHW";
    return Conv3DBackpropFusionUtilsPass::GetNodeAttrs(node, baseAttrs_, defaultFormat);
}

EsTensorHolder Conv3DBackpropFusionBasePass::CreateTransposeNode(
    EsGraphBuilder& builder, const EsTensorHolder& input,
    const std::vector<int32_t>& perm, const std::string& name, Format descFormat)
{
    EsTensorHolder output;
    FUSION_PASS_CHECK(!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(builder, output, input, perm, name, descFormat),
        OP_LOGE(GetNodeType().GetString(), "Create transpose node failed"),
        return nullptr);
    return output;
}

bool Conv3DBackpropFusionBasePass::MeetRequirements(const GNode& node)
{
    InitMember();
    if (!CheckSocAndIntrinsic() || !SaveDescsAndCheckDtype(node)) {
        OP_LOGD(GetNodeType().GetString(), "SOC or dtype check failed");
        return false;
    }
    OP_LOGD(GetNodeType().GetString(), "MeetRequirements passed");
    return true;
}

} // namespace ops
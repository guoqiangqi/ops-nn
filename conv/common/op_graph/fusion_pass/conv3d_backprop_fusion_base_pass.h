/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FUSION_BASE_PASS_H
#define CONV3D_BACKPROP_FUSION_BASE_PASS_H

#include <string>

#include "conv3d_backprop_fusion_utils_pass.h"
#include "ge/fusion/pass/decompose_pass.h"
#include "platform/soc_spec.h"

namespace ops {

class __attribute__((visibility("default"))) Conv3DBackpropFusionBasePass : public ge::fusion::DecomposePass {
public:
    explicit Conv3DBackpropFusionBasePass(const std::vector<ge::AscendString>& opTypes) : DecomposePass(opTypes) {}

protected:
    bool MeetRequirements(const ge::GNode& node) override;

    void InitMember();
    bool CheckSocAndIntrinsic();
    bool GetNodeAttrs(const ge::GNode& node);

    ge::es::EsTensorHolder CreateTransposeNode(ge::es::EsGraphBuilder& builder,
        const ge::es::EsTensorHolder& input, const std::vector<int32_t>& perm, const std::string& name,
        ge::Format descFormat);

    virtual bool SaveDescsAndCheckDtype(const ge::GNode& node) = 0;
    virtual void ResetSubclassMembers() {}
    virtual ge::AscendString GetNodeType() const = 0;
    virtual ge::fusion::GraphUniqPtr Replacement(const ge::GNode& node) = 0;

protected:
    Conv3DBackpropFusionUtils::BackpropDescInfo descInfo_ = {};
    Conv3DBackpropFusionUtils::BackpropBaseAttrs baseAttrs_ = {};
    bool isDynamic_ = false;
    NpuArch npuArch_ = NpuArch::DAV_RESV;
    ge::Format originFormat_ = ge::Format::FORMAT_NCDHW;
};

} // namespace ops

#endif // CONV3D_BACKPROP_FUSION_BASE_PASS_H
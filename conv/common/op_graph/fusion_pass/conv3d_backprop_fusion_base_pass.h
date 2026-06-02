/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FUSION_BASE_PASS_H
#define CONV3D_BACKPROP_FUSION_BASE_PASS_H

#include "conv3d_backprop_fusion_utils_pass.h"
#include "ge/fusion/pass/decompose_pass.h"

namespace ops {

// Conv3DBackprop属性结构体
struct Conv3DBackpropAttrs {
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = 0;
    std::string dataFormat;
    int64_t opImplModeEnum = 0;
    bool hf32 = false;

    void Reset()
    {
        strides.clear();
        pads.clear();
        dilations.clear();
        groups = 0;
        dataFormat = "";
        opImplModeEnum = 0;
        hf32 = false;
    }
};

/**
 * Conv3DBackprop融合规则基类
 * 用于适配InputV2和FilterV2的公共成员和方法
 */
class __attribute__((visibility("default"))) Conv3DBackpropFusionBasePass : public ge::fusion::DecomposePass {
public:
    explicit Conv3DBackpropFusionBasePass(const std::vector<ge::AscendString>& opTypes) : DecomposePass(opTypes) {}

protected:

    virtual void InitMember();

    virtual bool CheckSocAndIntrinsic();

    bool MeetRequirements(const ge::GNode& convBpInputNode) override;

    bool GetNodeDesc(const ge::GNode& node);

    bool GetNodeAttrs(const ge::GNode& node);

    bool UpdateNodeInputDescInfo(ge::GNode *node);

    virtual ge::AscendString GetNodeType() const = 0;

    virtual bool CheckTransposeNeeded() = 0;

    virtual ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convBpInputNode) = 0;

protected:
    NpuArch npuArch = NpuArch::DAV_RESV;

    ge::TensorDesc srcInDesc;   // input_size (InputV2) 或 x (FilterV2)
    ge::TensorDesc srcFltDesc;   // filter (InputV2) 或 filter_size (FilterV2)
    ge::TensorDesc srcDedyDesc;
    ge::TensorDesc srcOutDesc;

    Conv3DBackpropAttrs conv3dBpAttr;
};

} // namespace ops

#endif // CONV3D_BACKPROP_FUSION_BASE_PASS_H
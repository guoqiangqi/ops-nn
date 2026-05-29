/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H
#define CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H

#include "../../conv/common/op_graph/fusion_pass/conv3d_backprop_fusion_base_pass.h"

namespace ops {

class __attribute__((visibility("default"))) Conv3DBackpropInputToV2FusionPass : public Conv3DBackpropFusionBasePass {
public:
    explicit Conv3DBackpropInputToV2FusionPass(const std::vector<ge::AscendString>& opTypes) 
        : Conv3DBackpropFusionBasePass(opTypes) {}

protected:
    void GetInputIndex(int32_t& inputIdx0, int32_t& inputIdx1, int32_t& outBackpropIdx) const override;
    std::vector<int32_t> GetDtypeCheckInputIndices() const override;
    ge::AscendString GetNodeType() const override;
    bool CheckTransposeNeeded(const ge::GNode& node) override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convBpInputNode) override;

private:
    bool Creatconv3dBpInputTransposeGraph(
        ge::es::EsGraphBuilder& builder, 
        ge::es::EsTensorHolder& conv3dBpInputTrans, 
        ge::es::EsTensorHolder& inputSize,
        ge::es::EsTensorHolder& filter, 
        ge::es::EsTensorHolder& dedy);

    bool CreateOutputWithTranspose(
        ge::es::EsGraphBuilder& builder, 
        const ge::es::EsTensorHolder& conv3dBpInputV2, 
        ge::GNode* conv3dBpInputV2Node,
        ge::es::EsTensorHolder& transOutput);
};

} // namespace ops

#endif // CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H
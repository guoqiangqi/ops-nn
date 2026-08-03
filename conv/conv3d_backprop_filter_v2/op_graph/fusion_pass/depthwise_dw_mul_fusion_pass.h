/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DEPTHWISE_DW_MUL_FUSION_PASS_H
#define DEPTHWISE_DW_MUL_FUSION_PASS_H

#include "../../conv/common/op_graph/fusion_pass/conv_backprop_fusion_base_pass.h"
#include "log/log.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::fusion;
using namespace ge::es;

class __attribute__((visibility("default"))) DepthwiseDwMulFusionPass : public ConvBackpropFusionBasePass {
public:
    explicit DepthwiseDwMulFusionPass(const std::vector<AscendString>& opTypes) : ConvBackpropFusionBasePass(opTypes) {}

protected:
    ge::AscendString GetNodeType() const override;
    bool MeetRequirements(const GNode& matchedNode) override;
    GraphUniqPtr Replacement(const GNode& matchedNode) override;

private:
    bool ValidateFilterDesc(const GNode& matchedNode);
    bool GetResizeDepthwiseFilterShape(const std::vector<int64_t>& oriShape, ge::Format format,
                                       std::vector<int64_t>& resizeShape);
    bool ValidateArch35Descs(const ge::TensorDesc& outputDesc, const ge::TensorDesc& dedyDesc);
    void CreateBoundaryInputs(EsGraphBuilder& builder, EsTensorHolder& iXHolder, EsTensorHolder& iFilterSizeHolder,
                              EsTensorHolder& iGradOutputHolder);
    bool BuildTargetNode(EsGraphBuilder& builder, const std::string& targetOpType, const std::string& targetNodeName,
                         EsTensorHolder& iXHolder, EsTensorHolder& iFilterSizeHolder, EsTensorHolder& iGradOutputHolder,
                         GNode& targetNode, TensorDesc& targetOutDesc);
    bool BuildTargetGNode(EsGraphBuilder& builder, const std::string& targetOpType, const std::string& targetNodeName,
                          EsTensorHolder& iXHolder, EsTensorHolder& iFilterSizeHolder,
                          EsTensorHolder& iGradOutputHolder, GNode& targetNode);
    bool UpdateTargetNodeDescs(GNode& targetNode, TensorDesc& targetOutDesc);
    bool BuildReshapeNode(EsGraphBuilder& builder, const std::string& nodeNamePrefix, GNode& targetNode,
                          std::vector<int64_t>& reshapeOutShape, const TensorDesc& reshapeInDesc,
                          const TensorDesc& reshapeOutDescTemplate, EsTensorHolder& reshapeOutput,
                          TensorDesc& reshapeOutDesc);
    bool BuildOptionalTranspose(EsGraphBuilder& builder, ge::Format originFormat, const std::string& nodeNamePrefix,
                                EsTensorHolder& reshapeOutput, TensorDesc& finalOutDesc, EsTensorHolder& finalOutput);
};

} // namespace ops

#endif // DEPTHWISE_DW_MUL_FUSION_PASS_H

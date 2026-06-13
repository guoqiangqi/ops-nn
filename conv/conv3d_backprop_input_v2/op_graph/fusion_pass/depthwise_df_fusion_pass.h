/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DEPTHWISE_DF_FUSION_PASS_H
#define DEPTHWISE_DF_FUSION_PASS_H

#include <string>
#include <vector>

#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/fusion/pass/decompose_pass.h"

namespace ops {

const ge::AscendString DEPTHWISE_DF_OP = "DepthwiseConv2DBackpropInputD";
const ge::AscendString DEPTHWISE_DF_DYN_OP = "DepthwiseConv2DBackpropInput";
const ge::AscendString DEPTHWISE_DF_PASS_NAME = "DepthwiseDfFusionPass";

class __attribute__((visibility("default"))) DepthwiseDfFusionPass : public ge::fusion::DecomposePass {
public:
    explicit DepthwiseDfFusionPass(const std::vector<ge::AscendString>& opTypes)
        : DecomposePass(opTypes)
    {}

protected:
    bool MeetRequirements(const ge::GNode& node) override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& node) override;

private:
    bool CheckSocArch35() const;
    bool CheckDepthwiseDfDesc(const ge::GNode& node, const ge::TensorDesc& filterDesc, int64_t groups) const;
    bool BuildReshapeShape(const ge::Format& filterFormat, const std::vector<int64_t>& filterShapeDims,
                           std::vector<int64_t>& reshapeShapeVec) const;
    bool BuildTransposeNode(ge::es::EsGraphBuilder& builder, const ge::es::EsTensorHolder& input,
                            const ge::TensorDesc& filterDesc, ge::es::EsTensorHolder& transposeOutput,
                            ge::TensorDesc& transposeOutputDesc) const;
    bool BuildReshapeNode(ge::es::EsGraphBuilder& builder, const ge::es::EsTensorHolder& input,
                          const ge::TensorDesc& inputDesc, const std::vector<int64_t>& reshapeShapeVec,
                          const ge::TensorDesc& filterDesc, ge::es::EsTensorHolder& reshapeOutput) const;
    bool BuildDepthwiseDxNode(ge::es::EsGraphBuilder& builder, const ge::GNode& origNode,
                              const std::string& targetOpType,
                              const ge::es::EsTensorHolder& filterInput,
                              const ge::es::EsTensorHolder& gradOutputInput,
                              const std::vector<int64_t>& reshapeShapeVec,
                              ge::es::EsTensorHolder& output,
                              const ge::es::EsTensorHolder* inputSizeInput = nullptr) const;
};

} // namespace ops

#endif // DEPTHWISE_DF_FUSION_PASS_H

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NN_CONV_FUSION_BASE_PASS_H
#define NN_CONV_FUSION_BASE_PASS_H

#include <map>
#include <memory>
#include <set>
#include <vector>

#include "conv_fusion_utils_pass.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/subgraph_boundary.h"
#include "platform/soc_spec.h"
       
namespace ops {
using namespace ge;
using namespace fusion;

constexpr uint32_t CONV_NOT_CHANGED = 53608649;

// Conv fusion base pass is used for single node matching, multi nodes replacing
class __attribute__((visibility("default"))) ConvFusionBasePass : public FusionBasePass {
public:
    Status Run(GraphPtr &graph, CustomPassContext &pass_context) override;

protected:
    virtual std::unique_ptr<SubgraphBoundary> ConstructBoundary(const GNode &convNode) = 0;
    // Required in quantization scene for creating FixPipe node.
    virtual bool FixpipeFusionImpl(GraphPtr &graph, GNode &convNode, const CustomPassContext &pass_context) = 0;
    virtual void InitMember() = 0;
    virtual bool MeetRequirements(const GNode &convNode) = 0;
    virtual AscendString GetNodeType() const = 0;
    virtual std::map<std::string, NpuArch> GetSocSupportList() const = 0;
    virtual void PrintGraphStructure() const = 0;
    virtual GraphUniqPtr Replacement(const GNode &convNode) = 0;

protected:
    NpuArch npuArch;
    conv_fusion_utils_pass::ConvDescInfo convDescInfo = {};
};

} // namespace ops

#endif // NN_CONV_FUSION_BASE_PASS_H
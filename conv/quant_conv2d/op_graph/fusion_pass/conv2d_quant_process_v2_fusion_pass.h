/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://www.huaweicloud.com/legal/cann_v2/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef CONV2D_QUANT_PROCESS_V2_FUSION_PASS_H
#define CONV2D_QUANT_PROCESS_V2_FUSION_PASS_H

#include "fusion_pass/bias_optimize_quant_rollback_base.h"
#include "ge/fusion/pass/fusion_base_pass.h"

namespace ops {
namespace nn {
class Conv2DQuantProcessV2FusionPass : public BiasOptimizeQuantRollbackBase,
                                       public ge::fusion::FusionBasePass {
public:
    Conv2DQuantProcessV2FusionPass() = default;
    ~Conv2DQuantProcessV2FusionPass() override = default;
    Conv2DQuantProcessV2FusionPass(const Conv2DQuantProcessV2FusionPass &) = delete;
    Conv2DQuantProcessV2FusionPass &operator=(const Conv2DQuantProcessV2FusionPass &) = delete;

    ge::Status Run(ge::GraphPtr &graph, ge::CustomPassContext &passContext) override;

protected:
    ge::Status GetQuantProcessMode(const ge::GNodePtr &quantNode, const ge::GNodePtr &cubeNode,
                                   QuantProcessMode &quantProcessMode) override;
};

class ConvDTQuantProcessV2FusionPass : public BiasOptimizeQuantRollbackBase,
                                       public ge::fusion::FusionBasePass {
public:
    ConvDTQuantProcessV2FusionPass() = default;
    ~ConvDTQuantProcessV2FusionPass() override = default;
    ConvDTQuantProcessV2FusionPass(const ConvDTQuantProcessV2FusionPass &) = delete;
    ConvDTQuantProcessV2FusionPass &operator=(const ConvDTQuantProcessV2FusionPass &) = delete;

    ge::Status Run(ge::GraphPtr &graph, ge::CustomPassContext &passContext) override;

protected:
    uint32_t GetBiasInputIndex() const override { return 3U; }
    uint32_t GetInputSizeContainsBias() const override { return 4U; }
    uint32_t GetWeightInputIndex() const override { return 2U; }
    uint32_t GetBiasOptimizationModeIndex() const override
    {
        return static_cast<uint32_t>(HostOpMode::BIAS_OPTIMIZATION_MODE_CONVDT);
    }
    uint32_t GetWeightRollBackModeIndex() const override
    {
        return static_cast<uint32_t>(HostOpMode::WEIGHT_ROLL_BACK_MODE_CONVDT);
    }
    uint32_t GetBiasRollBackModeIndex() const override
    {
        return static_cast<uint32_t>(HostOpMode::BIAS_ROLL_BACK_MODE_CONVDT);
    }
    ge::Status GetQuantProcessMode(const ge::GNodePtr &quantNode, const ge::GNodePtr &cubeNode,
                                   QuantProcessMode &quantProcessMode) override;
};
} // namespace nn
} // namespace ops
#endif // CONV2D_QUANT_PROCESS_V2_FUSION_PASS_H

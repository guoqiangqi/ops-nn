/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file biasadd_conv_fusion_pass.h
 * \brief conv-biasadd fusion pass (conv + biasadd/add --> conv with bias)
 */
#ifndef BIASADD_CONV_FUSION_PASS_H
#define BIASADD_CONV_FUSION_PASS_H

#include <string>
#include <vector>

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace BiasaddConvFusion {

const std::string FUSION_NAME = "AABiasaddConvFusion";
const std::string INTRINSIC_FIX_PIPE_L0C2OUT = "Intrinsic_fix_pipe_l0c2out";
// Single-output R mode does not rebuild the Reshape, so the matched Reshape node will be removed.
const std::string RESHAPE_SINGLE_OUTPUT_PATTERN = "AABiasaddConvFusion_Conv3D_Add_R_single_output";
const std::string RESHAPE_DUAL_OUTPUT_PATTERN = "AABiasaddConvFusion_Conv3D_Add_R_dual_output";

constexpr int32_t CONV_CAPTURE = 0;
constexpr int32_t ADD_CAPTURE = 1;
constexpr int32_t RESHAPE_CAPTURE = 2;
constexpr int32_t BIAS_INPUT = 2;

const std::vector<std::string> CONV_TYPES = {"Conv2D", "DepthwiseConv2D", "Conv3D"};
const std::vector<std::string> ADD_TYPES = {"Add", "BiasAdd"};

} // namespace BiasaddConvFusion

class __attribute__((visibility("default"))) AABiasaddConvFusion : public ge::fusion::PatternFusionPass {
protected:
    std::vector<ge::fusion::PatternUniqPtr> Patterns() override;
    bool MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override;
    std::unique_ptr<ge::Graph> Replacement(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override;
};

} // namespace Conv
} // namespace NN
} // namespace Ops
#endif // BIASADD_CONV_FUSION_PASS_H

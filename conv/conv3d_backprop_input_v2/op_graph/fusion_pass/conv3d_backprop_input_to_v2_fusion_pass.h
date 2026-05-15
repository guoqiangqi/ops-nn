/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H
#define CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H

#include <memory>
#include <vector>
#include <map>
#include <string>

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"
#include "ge/es_tensor_holder.h"
#include "ge/es_graph_builder.h"

namespace ops {

static const std::string kPassName = "Conv3DBackpropInputToV2FusionPass";
static const std::string kConv3DBackpropInput = "Conv3DBackpropInput";
static const std::string kConv3DBackpropInputV2 = "Conv3DBackpropInputV2";

// Input indices for Conv3DBackpropInput
constexpr int32_t INPUT_SIZE_INDEX = 0;
constexpr int32_t FILTER_INDEX = 1;
constexpr int32_t OUT_BACKPROP_INDEX = 2;

// Output index
constexpr int32_t OUTPUT_INDEX = 0;

// Conv3D dimension length
constexpr int32_t CONV3D_DIM_LENGTH = 5;

// Dimension indices for NDHWC format
constexpr int64_t N_DIM_NDHWC_INDEX = 0;
constexpr int64_t H_DIM_NDHWC_INDEX = 2;
constexpr int64_t W_DIM_NDHWC_INDEX = 3;
constexpr int64_t C_DIM_NDHWC_INDEX = 4;

// PrecisionMode
constexpr int64_t HF32_PRECISION_MODE_INT = 0x40;

// Transpose perm vectors
// DHWCN -> NCDHW
const std::vector<int32_t> FILTER_TRANSPOSE_PERM = {4, 3, 0, 1, 2};
// NDHWC -> NCDHW
const std::vector<int32_t> DEDY_TRANSPOSE_PERM = {0, 4, 1, 2, 3};
// NCDHW -> NDHWC
const std::vector<int32_t> OUTPUT_TRANSPOSE_PERM = {0, 2, 3, 4, 1};

// Shape whitelists
const std::vector<std::vector<int64_t>> kOutputShapeWhitelist = {
    {256, 1, 8, 8, 512},
    {256, 1, 32, 32, 128},
    {256, 1, 8, 8, 1024},
    {256, 1, 16, 16, 256},
    {256, 1, 64, 64, 64},
    {256, 1, 32, 32, 256},
    {256, 1, 64, 64, 128},
    {256, 1, 128, 128, 3},
    {256, 1, 16, 16, 512},
    {64, 1, 32, 32, 128},
    {64, 1, 64, 64, 32}
};

const std::vector<std::vector<int64_t>> kFilterShapeWhitelist = {
    {1, 4, 4, 512, 1037},
    {1, 4, 4, 128, 269},
    {1, 4, 4, 1024, 1037},
    {1, 4, 4, 256, 525},
    {1, 4, 4, 64, 141},
    {1, 4, 4, 256, 781},
    {1, 4, 4, 128, 397},
    {1, 4, 4, 3, 205},
    {1, 4, 4, 512, 1549},
    {1, 5, 5, 128, 256},
    {1, 5, 5, 32, 128}
};

const std::vector<std::vector<int64_t>> kDedyShapeWhitelist = {
    {256, 1, 4, 4, 1037},
    {256, 1, 16, 16, 269},
    {256, 1, 4, 4, 1037},
    {256, 1, 8, 8, 525},
    {256, 1, 32, 32, 141},
    {256, 1, 16, 16, 781},
    {256, 1, 32, 32, 397},
    {256, 1, 64, 64, 205},
    {256, 1, 8, 8, 1549},
    {64, 1, 16, 16, 256},
    {64, 1, 32, 32, 128}
};

// Supported dtype map
const std::map<ge::DataType, std::string> Conv3ddx_Input_Dtype_Map = {
    {ge::DT_BF16, "bfloat16"},
    {ge::DT_FLOAT16, "float16"},
    {ge::DT_FLOAT, "float32"}
};

class __attribute__((visibility("default"))) Conv3DBackpropInputToV2FusionPass : public ge::fusion::PatternFusionPass {
protected:
    std::vector<ge::fusion::PatternUniqPtr> Patterns() override;
    bool MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override;
    ge::fusion::GraphUniqPtr Replacement(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override;

private:
    bool CheckPlatformSupport();
    bool CheckDtypeSupport(const ge::GNode& node);
    bool CheckTransposeNeeded(const ge::GNode& node);
    bool CheckShapeWhitelist(const std::vector<int64_t>& outputShape,
                             const std::vector<int64_t>& filterShape,
                             const std::vector<int64_t>& dedyShape);
    
    bool GetNodeAttrs(const ge::GNode& node,
                      std::vector<int64_t>& strides,
                      std::vector<int64_t>& pads,
                      std::vector<int64_t>& dilations,
                      int64_t& groups,
                      std::string& dataFormat,
                      int64_t& opImplModeEnum);

    // Helper function to create Transpose node
    ge::es::EsTensorHolder CreateTransposeNode(ge::es::EsGraphBuilder& builder,
                                               const ge::es::EsTensorHolder& input,
                                               const std::vector<int32_t>& perm,
                                               const std::string& nodeName);

    bool isDynamic = false;
};

} // namespace ops

#endif // CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H
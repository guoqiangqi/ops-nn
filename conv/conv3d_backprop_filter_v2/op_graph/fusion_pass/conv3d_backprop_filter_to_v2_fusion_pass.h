/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FILTER_TO_V2_FUSION_PASS_H
#define CONV3D_BACKPROP_FILTER_TO_V2_FUSION_PASS_H

#include <vector>
#include <string>

#include "common/op_graph/fusion_pass/conv3d_backprop_fusion_base_pass.h"

namespace ops {
namespace Conv3DBackpropFilterToV2 {

using ge::AscendString;
using ge::Format;

constexpr int32_t X_INDEX = 0;
constexpr int32_t FILTER_SIZE_INDEX = 1;

constexpr int64_t D_DIM_NCDHW_INDEX = 2;
constexpr int64_t C_DIM_NCDHW_INDEX = 1;

constexpr int64_t D_DIM_NDHWC_INDEX = 1;
constexpr int64_t C_DIM_NDHWC_INDEX = 4;

constexpr int64_t D_DIM_DHWCN_INDEX = 0;
constexpr int64_t H_DIM_DHWCN_INDEX = 1;
constexpr int64_t W_DIM_DHWCN_INDEX = 2;
constexpr int64_t C_DIM_DHWCN_INDEX = 3;
constexpr int64_t N_DIM_DHWCN_INDEX = 4;

constexpr int64_t CONDICTION_DIVIDE_K = 16 * 32 * 32;

const std::vector<int32_t> TRANSPOSE_PERM_NDHWC = {0, 2, 3, 4, 1};
const std::vector<int32_t> TRANSPOSE_PERM_DHWCN = {2, 3, 4, 1, 0};

const AscendString CONV3D_BACKPROP_FILTER = "Conv3DBackpropFilter";

} // namespace Conv3DBackpropFilterToV2

class __attribute__((visibility("default"))) Conv3DBackpropFilterToV2FusionPass : public Conv3DBackpropFusionBasePass {
public:
    explicit Conv3DBackpropFilterToV2FusionPass(const std::vector<ge::AscendString>& opTypes) : Conv3DBackpropFusionBasePass(opTypes) {}

protected:
    bool SaveDescsAndCheckDtype(const ge::GNode& node) override;
    ge::AscendString GetNodeType() const override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convBpFilterNode) override;

private:
    bool CheckTransposeNeeded(const ge::GNode& node);
};

} // namespace ops

#endif // CONV3D_BACKPROP_FILTER_TO_V2_FUSION_PASS_H
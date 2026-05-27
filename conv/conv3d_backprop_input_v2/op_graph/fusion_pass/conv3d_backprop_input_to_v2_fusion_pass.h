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

#include <vector>
#include <string>

#include "common/op_graph/fusion_pass/conv3d_backprop_fusion_base_pass.h"

namespace ops {
namespace Conv3DBackpropInputToV2 {

using ge::AscendString;
using ge::Format;

constexpr int32_t INPUT_SIZE_INDEX = 0;
constexpr int32_t FILTER_INDEX = 1;

const std::vector<int32_t> FILTER_TRANSPOSE_PERM = {4, 3, 0, 1, 2};
const std::vector<int32_t> DEDY_TRANSPOSE_PERM = {0, 4, 1, 2, 3};
const std::vector<int32_t> OUTPUT_TRANSPOSE_PERM = {0, 2, 3, 4, 1};

const std::vector<std::vector<int64_t>> OUTPUT_SHAPE_WHITELIST = {
    {256, 1, 8, 8, 512},   {256, 1, 32, 32, 128}, {256, 1, 8, 8, 1024},  {256, 1, 16, 16, 256},
    {256, 1, 64, 64, 64},  {256, 1, 32, 32, 256}, {256, 1, 64, 64, 128}, {256, 1, 128, 128, 3},
    {256, 1, 16, 16, 512}, {64, 1, 32, 32, 128},  {64, 1, 64, 64, 32}};

const std::vector<std::vector<int64_t>> FILTER_SHAPE_WHITELIST = {
    {1, 4, 4, 512, 1037}, {1, 4, 4, 128, 269}, {1, 4, 4, 1024, 1037}, {1, 4, 4, 256, 525},
    {1, 4, 4, 64, 141},   {1, 4, 4, 256, 781}, {1, 4, 4, 128, 397},   {1, 4, 4, 3, 205},
    {1, 4, 4, 512, 1549}, {1, 5, 5, 128, 256}, {1, 5, 5, 32, 128}};

const std::vector<std::vector<int64_t>> DEDY_SHAPE_WHITELIST = {
    {256, 1, 4, 4, 1037},  {256, 1, 16, 16, 269}, {256, 1, 4, 4, 1037},  {256, 1, 8, 8, 525},
    {256, 1, 32, 32, 141}, {256, 1, 16, 16, 781}, {256, 1, 32, 32, 397}, {256, 1, 64, 64, 205},
    {256, 1, 8, 8, 1549},  {64, 1, 16, 16, 256},  {64, 1, 32, 32, 128}};

const AscendString CONV3D_BACKPROP_INPUT = "Conv3DBackpropInput";

} // namespace Conv3DBackpropInputToV2

class __attribute__((visibility("default"))) Conv3DBackpropInputToV2FusionPass : public Conv3DBackpropFusionBasePass {
public:
    explicit Conv3DBackpropInputToV2FusionPass(const std::vector<ge::AscendString>& opTypes) : Conv3DBackpropFusionBasePass(opTypes) {}

protected:
    bool SaveDescsAndCheckDtype(const ge::GNode& node) override;
    ge::AscendString GetNodeType() const override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convBpInputNode) override;

private:
    bool CheckTransposeNeeded(const ge::GNode& node);

    bool UpdateConvNode(const ge::es::EsTensorHolder& conv,
        const ge::es::EsTensorHolder& input, const ge::es::EsTensorHolder& filter, const ge::es::EsTensorHolder& dedy);

    ge::es::EsTensorHolder CreateOutputWithTranspose(
        ge::es::EsGraphBuilder& builder, const ge::es::EsTensorHolder& conv, ge::GNode* convNode);
};

} // namespace ops

#endif // CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H